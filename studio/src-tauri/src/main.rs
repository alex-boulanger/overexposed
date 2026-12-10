#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::{env, fs};
use tauri::{
    ipc::Channel,
    menu::{Menu, MenuItem, PredefinedMenuItem, Submenu},
    AppHandle, Emitter, Manager,
};
use tempfile::{Builder, TempDir};

struct ActiveRender {
    id: String,
    pid: Option<i32>,
    cancelled: bool,
    staged: Option<PathBuf>,
    work: Option<PathBuf>,
}

impl ActiveRender {
    fn stop(&mut self) {
        self.cancelled = true;
        if let Some(pid) = self.pid {
            // The worker is the leader of a fresh process group shared with its FFmpeg children.
            unsafe { libc::kill(-pid, libc::SIGKILL) };
        }
    }
}

struct Jobs {
    active: Mutex<Option<ActiveRender>>,
    rendered_previews: Mutex<HashMap<Option<String>, PathBuf>>,
    previews: TempDir,
}

fn error(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn worker(app: &AppHandle, action: &str) -> Result<Command, String> {
    let resources = app.path().resource_dir().map_err(error)?.join("studio");
    let executable = resources.join("worker/overexposed-worker");
    let media = resources.join("ffmpeg");
    if executable.is_file() {
        for binary in ["ffmpeg", "ffprobe"] {
            if !media.join(binary).is_file() {
                return Err(format!(
                    "The installer is missing {binary}. Reinstall Overexposed Studio."
                ));
            }
        }
        let mut command = Command::new(executable);
        command.arg(action).env("PATH", media);
        return Ok(command);
    }
    if cfg!(debug_assertions) {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let python = env::var_os("OVEREXPOSED_PYTHON")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join(".venv/bin/python"));
        let mut command = Command::new(python);
        command
            .args(["-m", "overexposed_studio.worker", action])
            .env("PYTHONPATH", root.join("src"));
        return Ok(command);
    }
    Err("The installer is missing the render worker. Reinstall Overexposed Studio.".into())
}

#[tauri::command]
async fn probe_media(app: AppHandle, path: PathBuf) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let output = worker(&app, "probe")?.arg(path).output().map_err(error)?;
        let result: Value = serde_json::from_slice(&output.stdout).map_err(|_| {
            format!(
                "Could not inspect media. {}",
                String::from_utf8_lossy(&output.stderr)
            )
        })?;
        if output.status.success() {
            Ok(result)
        } else {
            Err(result["message"]
                .as_str()
                .unwrap_or("Could not inspect media.")
                .into())
        }
    })
    .await
    .map_err(error)?
}

#[tauri::command]
fn read_project(path: PathBuf) -> Result<Value, String> {
    let data = fs::read(&path).map_err(error)?;
    let mut project: Value = serde_json::from_slice(&data).map_err(error)?;
    // Relative clip paths travel with a project and are resolved when the artist opens it.
    if let Some(nodes) = project.get_mut("nodes").and_then(Value::as_array_mut) {
        for node in nodes.iter_mut().filter(|n| n["kind"] == "source") {
            if let Some(source) = node["path"]
                .as_str()
                .map(Path::new)
                .filter(|p| p.is_relative())
            {
                node["path"] = json!(parent(&path).join(source));
            }
        }
    }
    Ok(project)
}

fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

#[tauri::command]
fn write_project(path: PathBuf, mut project: Value) -> Result<(), String> {
    if let Some(nodes) = project.get_mut("nodes").and_then(Value::as_array_mut) {
        for node in nodes.iter_mut().filter(|n| n["kind"] == "source") {
            if let Some(source) = node["path"].as_str().map(Path::new) {
                if let Ok(relative) = source.strip_prefix(parent(&path)) {
                    node["path"] = json!(relative);
                }
            }
        }
    }
    let mut file = Builder::new()
        .prefix(".overexposed-")
        .tempfile_in(parent(&path))
        .map_err(error)?;
    serde_json::to_writer_pretty(file.as_file_mut(), &project).map_err(error)?;
    file.write_all(b"\n").map_err(error)?;
    file.as_file().sync_all().map_err(error)?;
    file.persist(path).map_err(error)?;
    Ok(())
}

#[derive(serde::Deserialize)]
struct RenderRequest {
    project: Value,
    mode: String,
    start: f64,
    duration: f64,
    destination: Option<PathBuf>,
    node_id: Option<String>,
}

#[tauri::command]
async fn render(
    app: AppHandle,
    id: String,
    request: RenderRequest,
    events: Channel<Value>,
) -> Result<PathBuf, String> {
    let command = worker(&app, "render")?;
    let jobs = app.state::<Jobs>();
    {
        let mut active = jobs.active.lock().unwrap();
        if active.is_some() {
            return Err("A render is already running.".into());
        }
        *active = Some(ActiveRender {
            id,
            pid: None,
            cancelled: false,
            staged: None,
            work: None,
        });
    }
    let render_app = app.clone();
    let result = tauri::async_runtime::spawn_blocking(move || {
        let jobs = render_app.state::<Jobs>();
        run_render(command, &jobs, request, events)
    })
    .await;
    jobs.active.lock().unwrap().take();
    result.map_err(error)?
}

fn run_render(
    mut command: Command,
    jobs: &Jobs,
    request: RenderRequest,
    events: Channel<Value>,
) -> Result<PathBuf, String> {
    let RenderRequest {
        project,
        mode,
        start,
        duration,
        destination,
        node_id,
    } = request;
    let suffix = match (mode.as_str(), &destination, node_id.as_deref()) {
        ("preview", None, None) => ".mp4",
        ("still", None, Some(id)) if !id.is_empty() => ".png",
        ("still", _, _) => return Err("Select a node for a still preview.".into()),
        ("export", Some(path), None)
            if path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4")) =>
        {
            ".mp4"
        }
        _ => return Err("Choose an MP4 destination for export.".into()),
    };
    if let Some(path) = destination
        .as_ref()
        .and_then(|path| path.canonicalize().ok())
    {
        let sources = project["nodes"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|node| node["kind"] == "source")
            .filter_map(|node| node["path"].as_str())
            .filter_map(|source| Path::new(source).canonicalize().ok());
        if sources.into_iter().any(|source| source == path) {
            return Err("Choose a destination different from the source clip.".into());
        }
    }

    let folder = destination
        .as_deref()
        .map(parent)
        .unwrap_or(jobs.previews.path());
    let staged = Builder::new()
        .prefix(".overexposed-")
        .suffix(suffix)
        .tempfile_in(folder)
        .map_err(error)?;
    let work = Builder::new()
        .prefix("overexposed-job-")
        .tempdir()
        .map_err(error)?;
    let mut stderr = tempfile::tempfile().map_err(error)?;
    let packet = serde_json::to_vec(&json!({
        "project": project, "mode": mode, "start": start, "duration": duration,
        "work": work.path(), "output": staged.path(), "node_id": node_id,
    }))
    .map_err(error)?;
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(stderr.try_clone().map_err(error)?)
        .process_group(0);
    let mut child = {
        let mut active = jobs.active.lock().unwrap();
        let job = active.as_mut().unwrap();
        if job.cancelled {
            return Err("Render cancelled.".into());
        }
        let child = command.spawn().map_err(error)?;
        job.pid = Some(child.id() as i32);
        job.staged = Some(staged.path().to_path_buf());
        job.work = Some(work.path().to_path_buf());
        child
    };
    let sent = child.stdin.take().unwrap().write_all(&packet);
    let mut failure = None;
    let mut finished = false;
    for line in BufReader::new(child.stdout.take().unwrap())
        .lines()
        .map_while(Result::ok)
    {
        if let Ok(message) = serde_json::from_str::<Value>(&line) {
            match message["event"].as_str() {
                Some("progress") => {
                    let _ = events.send(message);
                }
                Some("result") => finished = true,
                Some("error") => failure = message["message"].as_str().map(str::to_owned),
                _ => {}
            }
        }
    }
    let status = child.wait().map_err(error)?;
    let mut active = jobs.active.lock().unwrap();
    let job = active.as_mut().unwrap();
    job.pid = None;
    if job.cancelled {
        return Err("Render cancelled.".into());
    }
    if let Some(message) = failure {
        return Err(message);
    }
    sent.map_err(error)?;
    if !status.success() || !finished {
        use std::io::{Read, Seek};
        let _ = stderr.rewind();
        let mut detail = String::new();
        let _ = stderr.take(4096).read_to_string(&mut detail);
        return Err(format!(
            "The render worker stopped unexpectedly. {}",
            detail.trim()
        ));
    }
    if staged.as_file().metadata().map_err(error)?.len() == 0 {
        return Err("The render worker produced an empty file.".into());
    }
    if let Some(path) = destination {
        staged.persist(&path).map_err(error)?;
        return Ok(path);
    }

    // Use a visible name so the WebView's asset scope can resolve the preview.
    let name = staged.path().file_name().unwrap().to_string_lossy();
    let path = jobs.previews.path().join(name.trim_start_matches('.'));
    staged.persist(&path).map_err(error)?;
    if let Some(old) = jobs
        .rendered_previews
        .lock()
        .unwrap()
        .insert(node_id, path.clone())
    {
        let _ = fs::remove_file(old);
    }
    Ok(path)
}

#[tauri::command]
fn cancel_render(jobs: tauri::State<'_, Jobs>, id: String) {
    if let Some(job) = jobs
        .active
        .lock()
        .unwrap()
        .as_mut()
        .filter(|job| job.id == id)
    {
        job.stop();
    }
}

fn studio_menu(app: &AppHandle) -> tauri::Result<Menu<tauri::Wry>> {
    let menu = Menu::default(app)?;
    let file = match menu.items()?.into_iter().find_map(|item| {
        item.as_submenu()
            .filter(|submenu| submenu.text().as_deref().ok() == Some("File"))
            .cloned()
    }) {
        Some(file) => file,
        None => {
            let file = Submenu::new(app, "File", true)?;
            menu.insert(&file, 1)?;
            file
        }
    };
    file.insert_items(
        &[
            &MenuItem::with_id(app, "studio-new", "New Project", true, Some("CmdOrCtrl+N"))?,
            &MenuItem::with_id(
                app,
                "studio-open",
                "Open Project…",
                true,
                Some("CmdOrCtrl+O"),
            )?,
            &MenuItem::with_id(
                app,
                "studio-save",
                "Save Project",
                true,
                Some("CmdOrCtrl+S"),
            )?,
            &PredefinedMenuItem::separator(app)?,
            &MenuItem::with_id(
                app,
                "studio-export",
                "Export MP4…",
                true,
                Some("CmdOrCtrl+Shift+E"),
            )?,
            &PredefinedMenuItem::separator(app)?,
        ],
        0,
    )?;
    Ok(menu)
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .menu(studio_menu)
        .on_menu_event(|app, event| {
            let id = event.id().as_ref();
            if matches!(
                id,
                "studio-new" | "studio-open" | "studio-save" | "studio-export"
            ) {
                let _ = app.emit_to("main", "studio-file", id);
            }
        })
        .setup(|app| {
            let base = app.path().app_cache_dir()?.join("previews");
            fs::create_dir_all(&base)?;
            app.manage(Jobs {
                active: Mutex::new(None),
                rendered_previews: Mutex::new(HashMap::new()),
                previews: Builder::new().prefix("session-").tempdir_in(base)?,
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            probe_media,
            read_project,
            write_project,
            render,
            cancel_render
        ])
        .build(tauri::generate_context!())
        .expect("could not initialize Overexposed Studio")
        .run(|app, event| {
            if matches!(event, tauri::RunEvent::Exit) {
                let jobs = app.state::<Jobs>();
                if let Some(job) = jobs.active.lock().unwrap().as_mut() {
                    job.stop();
                    if let Some(path) = &job.staged {
                        let _ = fs::remove_file(path);
                    }
                    if let Some(path) = &job.work {
                        let _ = fs::remove_dir_all(path);
                    }
                }
                let _ = fs::remove_dir_all(jobs.previews.path());
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{mpsc, Arc};
    use std::time::Duration;

    #[test]
    fn cancelled_encode_preserves_an_existing_export() {
        let dir = tempfile::tempdir().unwrap();
        let destination = dir.path().join("export.mp4");
        fs::write(&destination, b"existing export").unwrap();
        let jobs = Arc::new(Jobs {
            active: Mutex::new(Some(ActiveRender {
                id: "test".into(),
                pid: None,
                cancelled: false,
                staged: None,
                work: None,
            })),
            rendered_previews: Mutex::new(HashMap::new()),
            previews: tempfile::tempdir().unwrap(),
        });
        let (ready, wait_for_encode) = mpsc::channel();
        let events = Channel::new(move |_| {
            let _ = ready.send(());
            Ok(())
        });
        let request = RenderRequest {
            project: json!({"nodes": []}),
            mode: "export".into(),
            start: 0.0,
            duration: 3.0,
            destination: Some(destination.clone()),
            node_id: None,
        };
        let mut command = Command::new("/bin/sh");
        command.args([
            "-c",
            r#"
            /bin/cat >/dev/null
            /bin/sleep 15 &
            printf '%s\n' '{"event":"progress","stage":"Encoding MP4","fraction":0.8}'
            wait
        "#,
        ]);
        let active_jobs = jobs.clone();
        let start = std::time::Instant::now();
        let render = std::thread::spawn(move || run_render(command, &active_jobs, request, events));
        wait_for_encode
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        let (staged, work) = {
            let mut active = jobs.active.lock().unwrap();
            let job = active.as_mut().unwrap();
            job.stop();
            (job.staged.clone().unwrap(), job.work.clone().unwrap())
        };
        assert_eq!(render.join().unwrap().unwrap_err(), "Render cancelled.");
        assert!(start.elapsed() < Duration::from_secs(10));
        assert_eq!(fs::read(destination).unwrap(), b"existing export");
        assert!(!staged.exists());
        assert!(!work.exists());
    }
}

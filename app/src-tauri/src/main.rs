//! The app shell: starts the Python worker (`ovx serve`) from the repo's .venv, and stops it on quit.
//! Everything else happens in the web view, which talks to the worker over HTTP on 127.0.0.1:8765.

use std::path::PathBuf;
use std::process::{Child, Command};
use std::sync::Mutex;

struct Worker(Mutex<Option<Child>>);

fn repo() -> PathBuf {
    // app/src-tauri → the repo root. This app only runs from its checkout, on this Mac.
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("repo root")
}

fn start_worker() -> Option<Child> {
    let root = repo();
    let ovx = root.join(".venv/bin/ovx");
    let mut cmd = Command::new(&ovx);
    cmd.args(["serve", "--port", "8765", "--follow-parent"]).current_dir(&root);
    unsafe {
        use std::os::unix::process::CommandExt;
        cmd.pre_exec(|| {
            libc::setpgid(0, 0); // its own process group: quitting stops it and its renders
            Ok(())
        });
    }
    match cmd.spawn() {
        Ok(child) => Some(child),
        Err(err) => {
            eprintln!("could not start {}: {err} (run `uv sync` in {})", ovx.display(), root.display());
            None
        }
    }
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(Worker(Mutex::new(start_worker())))
        .build(tauri::generate_context!())
        .expect("tauri app")
        .run(|app, event| {
            if let tauri::RunEvent::Exit = event {
                use tauri::Manager;
                if let Some(child) = app.state::<Worker>().0.lock().unwrap().take() {
                    unsafe { libc::killpg(child.id() as i32, libc::SIGTERM) };
                }
            }
        });
}

import { useEffect, useRef } from 'react'
import { version } from '../package.json'

/** Help › About: version and the credits the bundled assets require. */
export function About({ close }: { close: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => { dialog.current?.showModal() }, [])
  return <dialog className="about" ref={dialog} onClose={close} aria-labelledby="about-title">
    <div className="panel-title"><h2 id="about-title">About Overexposed Studio</h2></div>
    <div className="about-body">
      <p className="about-name">Overexposed Studio</p>
      <p className="mono">Version {version}</p>
      <h3>Credits</h3>
      <ul>
        <li>Fugue Icons © 2013 Yusuke Kamiyamane, licensed under Creative Commons Attribution 3.0. p.yusukekamiyamane.com</li>
        <li>IBM Plex Mono © 2017 IBM Corp. and Space Grotesk © 2020 The Space Grotesk Project Authors, both licensed under the SIL Open Font License 1.1.</li>
        <li>FFmpeg and x264 are bundled with their sources and licence notices in the app’s Resources folder.</li>
      </ul>
      <form method="dialog" className="about-actions"><button className="push primary" autoFocus>Close</button></form>
    </div>
  </dialog>
}

"""Run the local UI or manage its background process."""
from pathlib import Path
import argparse
import json
import os
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tripmind.runtime import ensure_runtime


def owned_process(state):
    proc = Path('/proc') / str(state.get('pid', 0))
    try:
        command = (proc / 'cmdline').read_bytes()
        valid = (proc / 'cwd').resolve() == ROOT and b'scripts.run' in command
        # Recognize either supported application entrypoint.
        valid = valid or ((proc / 'cwd').resolve() == ROOT and b'app.py' in command.split(b'\0'))
        return bool(valid) and (proc / 'stat').read_text().split()[2] != 'Z'
    except (OSError, IndexError):
        return False


def launch_app(port):
    """Use the same styling, JavaScript and head configuration as app.py."""
    import app

    print('Personalization:', app.service.personalization_status, flush=True)
    return app.launch_demo(server_name='127.0.0.1', server_port=port, share=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--background', action='store_true')
    group.add_argument('--stop', action='store_true')
    group.add_argument('--status', action='store_true')
    parser.add_argument('--device', help='Override configured scorer device, e.g. cpu or cuda:1')
    parser.add_argument('--port', type=int, default=7861)
    args = parser.parse_args()
    ensure_runtime()
    os.chdir(ROOT)
    if args.device:
        os.environ["TRIPMIND_PREFERENCE_DEVICE"] = args.device
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    pidfile = ROOT / 'run/app.json'
    state = json.loads(pidfile.read_text()) if pidfile.exists() else {}
    running = owned_process(state)
    if args.status:
        print(json.dumps(dict(running=running, **state), ensure_ascii=False))
        return
    if args.stop:
        if running:
            os.kill(state['pid'], signal.SIGTERM)
            for _ in range(80):
                if not owned_process(state):
                    break
                time.sleep(.25)
            else:
                raise SystemExit('Process is still stopping; inspect logs/app.log')
        pidfile.unlink(missing_ok=True)
        print('App stopped' if running else 'App is not running')
        return
    if running and state.get("pid") != os.getpid():
        raise SystemExit(f"App already running: PID {state['pid']}, port {state['port']}")
    if args.background:
        (ROOT / 'run').mkdir(exist_ok=True)
        (ROOT / 'logs').mkdir(exist_ok=True)
        env = dict(os.environ, PYTHONUNBUFFERED='1')
        with (ROOT / 'logs/app.log').open('a') as log:
            process = subprocess.Popen([sys.executable, '-m', 'scripts.run', '--port', str(args.port)],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        pidfile.write_text(json.dumps(dict(pid=process.pid, port=args.port)))
        import requests
        session = requests.Session()
        session.trust_env = False
        for _ in range(120):
            if process.poll() is not None:
                raise SystemExit('App exited; inspect logs/app.log')
            try:
                if session.get(f'http://127.0.0.1:{args.port}/config', timeout=1).ok:
                    print(f'App ready: PID {process.pid}, http://127.0.0.1:{args.port}')
                    return
            except requests.RequestException:
                pass
            time.sleep(.5)
        raise SystemExit('Startup pending; inspect logs/app.log')
    os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
    launch_app(args.port)

if __name__ == '__main__':
    main()

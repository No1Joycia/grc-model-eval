"""Internal isolated-runtime entry point; public commands live in cli.py."""
import json
from pathlib import Path
import sys
import os
import socket
import threading
import time
from .common import status, write


def main():
    action, root, options = sys.argv[1:]
    options = json.loads(options)
    stop = threading.Event()
    def heartbeat():
        while not stop.is_set():
            record = dict(pid=os.getpid(), host=socket.gethostname(), epoch=time.time(), active=True)
            torch = sys.modules.get('torch')
            if torch is not None and torch.cuda.is_initialized():
                record.update(gpu_allocated_gib=torch.cuda.memory_allocated() / 2**30,
                              gpu_reserved_gib=torch.cuda.memory_reserved() / 2**30)
            write(Path(root) / 'heartbeat.json', record)
            stop.wait(15)
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        status(Path(root), action + '_starting')
        if action == 'prepare':
            from .prepare import prepare
            result = prepare(root)
        elif action in ('check', 'train'):
            from . import training
            result = getattr(training, action)(root, **options)
        elif action in ('export', 'probe', 'verify_export'):
            from . import exporting
            result = getattr(exporting, action)(root, **options)
            if action == 'export':
                from .config import load
                if load(root)['storage']['remote']:
                    from .storage import backup
                    backup(root)
        else:
            raise ValueError('Unknown internal worker action')
        if action == 'prepare':
            status(Path(root), 'prepared', counts=result['report']['counts'])
        elif action in ('export', 'probe', 'verify_export'):
            status(Path(root), action + '_completed')
        print(json.dumps(result, indent=2))
    except BaseException as error:
        status(Path(root), 'failed', stage=action, error=str(error), recovery='Inspect error; settings unchanged. Resume only from a complete checkpoint.')
        raise
    finally:
        stop.set()
        thread.join(timeout=2)
        write(Path(root) / 'heartbeat.json', dict(pid=os.getpid(), host=socket.gethostname(), epoch=time.time(), active=False))


if __name__ == '__main__':
    main()

"""Keep the status listener alive during bounded GPU drain on SIGTERM."""

import threading

from gunicorn.workers.gthread import ThreadWorker


class GPUWorker(ThreadWorker):
    def handle_exit(self, sig, frame):
        if not hasattr(self, "wsgi"):
            return super().handle_exit(sig, frame)
        engine = self.wsgi.extensions["engine"]
        if engine.draining:
            return
        engine.draining = True

        def drain():
            with engine.idle:
                if not engine.idle.wait_for(lambda: engine.active is None, max(0, self.cfg.graceful_timeout - 10)):
                    engine.runner.shutdown_event.set()
                    # Use the remaining Gunicorn grace to publish the interruption receipt.
                    engine.idle.wait_for(lambda: engine.active is None, 8)
            super(GPUWorker, self).handle_exit(sig, frame)

        threading.Thread(target=drain, daemon=True).start()

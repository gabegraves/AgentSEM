"""Overlap one settings request and its simulated wait on a warm HTTP/2 client."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

from .episode import Instrument, _controls_match, _ordered_settings, budget
from .model import NoTarget


class PairedInstrument(Instrument):
    """Only one set can be in flight. A later exposure must prove its own settings."""

    _overlap_controls = True
    delay = 0.04

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._writer = ThreadPoolExecutor(max_workers=1)
        self.reordered = 0

    def close(self):
        self._writer.shutdown()
        super().close()

    def _step(self, settings, seconds, *, ordered=False):
        if self.state is None and not settings.get("xover"):
            raise ValueError(
                "Only an opening crossover probe can precede the state read"
            )
        # After a separate PNG was needed, finish the next write before
        # exposing. That permits a direct PNG if the stream is still late.
        # A verified raster restores overlap for the following command.
        if not settings or self._stream_late or ordered:
            return super()._step(settings, seconds)
        # A wait that outruns the particle pump can spend the entire
        # settling period in high vacuum. Order this transition only.
        if (
            settings.get("lowVac")
            and settings.get("pres") == 150
            and settings.get("detector") == "lvd"
            and self.state is not None
            and not self.state["controls"]["lowVac"]
        ):
            return super()._step(settings, seconds)
        self._verify_session(self.session, self.task)
        if self.state is not None:
            budget(self.state)
        settings = _ordered_settings(settings)
        sent = threading.Event()

        def signal(name, info):
            if name == "http2.send_request_body.complete":
                sent.set()

        attempts = 0

        def update():
            nonlocal attempts
            attempts += 1
            return self.session.client.request(
                "POST",
                self.session.base + "/controls",
                json={"values": settings},
                extensions={"trace": signal},
            ).json()

        self.trace.log("set", values=settings)
        write = self._writer.submit(copy_context().run, self._call, update)
        # A non-HTTP/2 response or a pre-send error follows the serial path.
        write.add_done_callback(lambda _: sent.set())
        sent.wait()
        if self._stream is None:
            # Without row metadata there is no way to authenticate an
            # overlapping exposure, so finish the control call first.
            write.result()
        elif not write.done():
            time.sleep(self.delay)
        if write.done() and not write.result()["ok"]:
            raise NoTarget("Settings refused")
        try:
            exposure = self._exposure(seconds)
        except Exception:
            # Drain the writer even if the wait fails. Never retry an uncertain write.
            write.exception()
            raise
        after = exposure[0]
        if after["readouts"]["touchAlarm"]:
            self.observe(after)
            write.exception()
            raise NoTarget("Stage alarm")
        result = write.result()
        self.trace.log(
            "applied",
            applied=result.get("applied", {}),
            response={k: result[k] for k in ("ok", "applied", "errors") if k in result},
            **{k: after[k] for k in ("readouts", "controls", "run")},
        )
        if not result["ok"]:
            raise NoTarget("Settings refused")
        if self.state is None:
            self.trace.log(
                "initial",
                from_tick=True,
                **{k: after[k] for k in ("readouts", "controls", "run")},
            )
            budget(after)
        if attempts == 1 and _controls_match(after["controls"], settings):
            return exposure
        self.reordered += 1
        self.observe(after)
        self.trace.log("reordered", **self.state)
        if not _controls_match(self.read()["controls"], settings):
            raise NoTarget("Controls clamped")
        budget(self.state)
        return self._exposure(seconds, reason="reordered")

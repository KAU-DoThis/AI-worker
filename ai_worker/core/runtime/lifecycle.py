"""신호 처리: Ctrl+C·SIGTERM을 받으면 '종료 중' 신호를 켠다. 두 번째 신호는 기다리지 않고 끝낸다. (6단계)

리눅스는 이벤트 루프의 신호 처리기, 윈도우는 signal.signal(SIGINT·SIGBREAK)로 같은 일을 한다.
"""
from __future__ import annotations

import asyncio
import signal
import sys
from collections.abc import Callable


def install(stopping: asyncio.Event, on_second: Callable[[], None]) -> Callable[[], None]:
    """처리기를 걸고, 원래대로 되돌리는 함수를 돌려준다."""
    loop = asyncio.get_running_loop()
    count = 0

    def fire() -> None:
        nonlocal count
        count += 1
        if count == 1:
            stopping.set()
        else:
            on_second()

    if sys.platform != "win32":
        sigs = (signal.SIGINT, signal.SIGTERM)
        for sig in sigs:
            loop.add_signal_handler(sig, fire)

        def undo() -> None:
            for sig in sigs:
                loop.remove_signal_handler(sig)
        return undo

    sigs = [signal.SIGINT] + ([signal.SIGBREAK] if hasattr(signal, "SIGBREAK") else [])
    previous = {sig: signal.getsignal(sig) for sig in sigs}
    for sig in sigs:
        signal.signal(sig, lambda *_: loop.call_soon_threadsafe(fire))

    def undo_win() -> None:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return undo_win

"""
PyAV-based Kivy video provider.

Used as a fallback when ffpyplayer is not available (e.g. macOS with
Homebrew's modern ffmpeg which dropped libpostproc from its public headers).

Requires the `av` package (PyAV), already listed in requirements.txt.
"""

import time
from threading import Thread
from queue import Queue, Empty

import av
from kivy.clock import Clock
from kivy.core.video import VideoBase
from kivy.graphics.texture import Texture
from kivy.logger import Logger


class VideoAV(VideoBase):
    """Video provider backed by PyAV (the `av` package)."""

    def __init__(self, **kwargs):
        self._container = None
        self._video_stream = None
        self._frame_iter = None
        self._texture = None
        self._duration = 0.0
        self._position = 0.0
        self._fps = 25.0
        self._next_frame_due = 0.0   # wall-clock time of next frame
        self._decode_thread = None
        self._frame_queue = Queue(maxsize=16)
        self._stop_decode = False
        super().__init__(**kwargs)

    # ------------------------------------------------------------------
    # VideoBase interface
    # ------------------------------------------------------------------

    def load(self):
        try:
            self._container = av.open(self._filename)
            streams = self._container.streams.video
            if not streams:
                Logger.warning("VideoAV: no video stream in %s", self._filename)
                return
            self._video_stream = streams[0]
            # Duration
            if self._container.duration:
                self._duration = float(self._container.duration) / av.time_base
            elif (self._video_stream.duration is not None
                  and self._video_stream.time_base):
                self._duration = (float(self._video_stream.duration)
                                  * float(self._video_stream.time_base))
            # FPS
            rate = self._video_stream.average_rate
            if rate:
                self._fps = float(rate)
            Logger.info(
                "VideoAV: loaded %s  duration=%.1fs  fps=%.1f",
                self._filename, self._duration, self._fps,
            )
            self.dispatch("on_load")
        except Exception as exc:
            Logger.error("VideoAV: load error – %s", exc)

    def unload(self):
        self._stop_decode = True
        if self._decode_thread and self._decode_thread.is_alive():
            self._decode_thread.join(timeout=2)
        self._decode_thread = None
        self._frame_iter = None
        if self._container:
            try:
                self._container.close()
            except Exception:
                pass
            self._container = None
        self._texture = None
        self._state = ""

    def play(self):
        if self._state == "playing":
            return
        if not self._container:
            return
        self._state = "playing"
        self._stop_decode = False
        self._next_frame_due = time.time()
        self._start_decode()

    def pause(self):
        self._state = "paused"

    def stop(self):
        self._state = ""
        self._stop_decode = True
        self._position = 0.0
        self._flush_queue()
        # Reopen so we can play from the start again
        if self._container:
            try:
                self._container.seek(0)
                self._start_decode()
            except Exception:
                pass
        self._stop_decode = True  # paused after seek

    def seek(self, percent, precise=True):
        was_playing = self._state == "playing"
        self._stop_decode = True
        if self._decode_thread and self._decode_thread.is_alive():
            self._decode_thread.join(timeout=1)
        self._flush_queue()

        target_sec = percent * self._duration
        self._position = target_sec
        if self._container and self._video_stream:
            try:
                ts = int(target_sec / float(self._video_stream.time_base))
                self._container.seek(ts, stream=self._video_stream)
            except Exception as exc:
                Logger.warning("VideoAV: seek error – %s", exc)

        if was_playing:
            self._stop_decode = False
            self._next_frame_due = time.time()
            self._start_decode()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    def _get_duration(self):
        return self._duration

    def _get_position(self):
        return self._position

    def _get_texture(self):
        return self._texture

    def _get_state(self):
        return self._state

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _flush_queue(self):
        while True:
            try:
                self._frame_queue.get_nowait()
            except Empty:
                break

    def _start_decode(self):
        self._decode_thread = Thread(target=self._decode_worker, daemon=True)
        self._decode_thread.start()

    def _decode_worker(self):
        """Background thread: decode video frames and put them in the queue."""
        if not self._container or not self._video_stream:
            return
        try:
            for packet in self._container.demux(self._video_stream):
                if self._stop_decode:
                    break
                for frame in packet.decode():
                    if self._stop_decode:
                        return
                    pts = (
                        float(frame.pts * self._video_stream.time_base)
                        if frame.pts is not None
                        else self._position
                    )
                    try:
                        self._frame_queue.put((pts, frame), timeout=2)
                    except Exception:
                        if self._stop_decode:
                            return
        except Exception as exc:
            if not self._stop_decode:
                Logger.error("VideoAV: decode error – %s", exc)
        finally:
            if not self._stop_decode:
                self._frame_queue.put(None)  # sentinel = EOS

    def _update(self, dt):
        """Called by Clock every frame; advances the texture when a frame is due."""
        if self._state != "playing":
            return

        now = time.time()
        if now < self._next_frame_due:
            return  # not yet time for the next frame

        try:
            item = self._frame_queue.get_nowait()
        except Empty:
            return  # decoder hasn't caught up yet; wait

        if item is None:
            # End of stream
            Clock.schedule_once(lambda dt: self._do_eos())
            return

        pts, frame = item
        self._position = pts
        self._next_frame_due = now + (1.0 / self._fps)

        self._blit_frame(frame)

    def _blit_frame(self, frame):
        """Convert a PyAV frame to a Kivy texture and dispatch on_frame."""
        try:
            arr = frame.to_ndarray(format="rgb24")
        except Exception as exc:
            Logger.warning("VideoAV: frame conversion error – %s", exc)
            return

        height, width, _ = arr.shape
        data = bytes(arr)

        if self._texture is None or self._texture.size != (width, height):
            self._texture = Texture.create(size=(width, height), colorfmt="rgb")
            self._texture.flip_vertical()

        self._texture.blit_buffer(data, colorfmt="rgb", bufferfmt="ubyte")
        self.dispatch("on_frame")

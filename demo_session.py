"""Gallery and inference transitions owned by a single Gradio session."""

import asyncio
import os
import shutil
import weakref
from dataclasses import dataclass, field
from enum import Enum, auto
from threading import Lock

import gradio as gr


NO_RECONSTRUCTION = "No reconstruction available. Please click the Reconstruct button first."


class Empty(Enum):
    INITIAL = auto()
    CLEARED = auto()


class PreparingUpload:
    """Identity of a selection whose images are still being prepared."""


class Inference(Enum):
    REQUIRED = auto()
    RUNNING = auto()


@dataclass
class Predictions:
    # A GLB on disk can be left over from an earlier inference on the same images.
    rendered_settings: set = field(default_factory=set)


@dataclass
class Reconstruction:
    model: str
    log: str
    frame: str
    choices: list

    def outputs(self):
        return self.model, self.log, gr.Dropdown(choices=self.choices, value=self.frame, interactive=True)


@dataclass
class Gallery:
    directory: str
    inference: Inference | Predictions = Inference.REQUIRED
    worker: Lock = field(default_factory=Lock)
    requested_view: tuple | None = None
    borrowed: bool = False


class DemoSession:
    def __init__(self):
        self.selection = Empty.INITIAL
        self.submitted_selection = None

    def clear(self):
        self.selection = Empty.CLEARED

    def start_submit(self):
        # The clear, loading message and inference are separate Gradio events.
        # Remember which selection the user clicked without retaining its files.
        self.submitted_selection = weakref.ref(self.selection)

    def submit_is_current(self):
        return self.submitted_selection is None or self.submitted_selection() is self.selection

    async def prepare(self, prepare, *inputs):
        pending = self.selection = PreparingUpload()

        def stage():
            _, directory, paths, log = prepare(*inputs)
            if directory is None:
                return Empty.CLEARED, None, paths, log
            gallery = Gallery(directory)
            # The last user of the files may be a cancelled background job.
            weakref.finalize(gallery, shutil.rmtree, os.path.abspath(directory), ignore_errors=True)
            return gallery, directory, paths, log

        try:
            selection, directory, paths, log = await asyncio.to_thread(stage)
        except (OSError, ValueError) as error:
            if self.selection is not pending:
                return gr.skip()
            self.clear()
            return None, None, None, str(error), self

        if self.selection is not pending:
            return gr.skip()
        self.selection = selection
        return None, directory, paths, log, self

    def _selection_for(self, target_dir):
        may_borrow = self.selection is Empty.INITIAL or (
            isinstance(self.selection, Gallery) and self.selection.borrowed and self.selection.directory != target_dir
        )
        if may_borrow and target_dir and os.path.isdir(target_dir):
            # API clients may supply an existing directory directly. It remains caller-owned.
            gallery = self.selection = Gallery(target_dir, borrowed=True)
            if os.path.isfile(os.path.join(target_dir, "predictions.npz")):
                gallery.inference = Predictions()
        return self.selection

    async def reconstruct(self, reconstruct, target_dir, conf_thres, frame_filter, show_cam):
        current = self.submit_is_current()
        self.submitted_selection = None
        if not current:
            return gr.skip()
        gallery = self._selection_for(target_dir)
        if isinstance(gallery, PreparingUpload):
            return gr.skip()
        if not isinstance(gallery, Gallery):
            return None, "No valid target directory found. Please upload first.", gr.skip()
        if gallery.directory != target_dir:
            return gr.skip()

        settings = (conf_thres, frame_filter, show_cam)
        gallery.requested_view = settings

        def infer():
            # Cancelling the waiting callback cannot stop the model thread.
            # Keep its files and lock until all prediction writes finish.
            with gallery.worker:
                if self.selection is not gallery:
                    return None
                gallery.inference = Inference.RUNNING
                try:
                    result = reconstruct(gallery.directory, *settings)
                except Exception:
                    gallery.inference = Inference.REQUIRED
                    raise
                gallery.inference = Predictions({(conf_thres, result.frame, show_cam)})
                return result

        try:
            result = await asyncio.to_thread(infer)
        except Exception:
            if self.selection is not gallery:
                return gr.skip()
            raise
        if self.selection is not gallery:
            return gr.skip()
        if gallery.requested_view != settings:
            # A later control event owns the viewer and log. Keep its selected
            # frame when updating the choices supplied by this reconstruction.
            return gr.skip(), gr.skip(), gr.update(choices=result.choices, interactive=True)
        return result.outputs()

    async def visualize(self, visualize, target_dir, conf_thres, frame_filter, show_cam, is_example):
        gallery = self._selection_for(target_dir)
        if isinstance(gallery, PreparingUpload):
            return gr.skip()
        if not isinstance(gallery, Gallery):
            return None, NO_RECONSTRUCTION
        if gallery.directory != target_dir:
            return gr.skip()
        settings = (conf_thres, frame_filter, show_cam)
        gallery.requested_view = settings

        def current():
            return self.selection is gallery and gallery.requested_view == settings

        def render():
            with gallery.worker:
                if not current():
                    return gr.skip()
                if not isinstance(gallery.inference, Predictions) or is_example == "True":
                    return None, NO_RECONSTRUCTION
                model, log = visualize(
                    target_dir, *settings, is_example,
                    use_cached_render=settings in gallery.inference.rendered_settings,
                )
                if model is not None:
                    gallery.inference.rendered_settings.add(settings)
                return model, log

        try:
            result = await asyncio.to_thread(render)
        except Exception:
            if not current():
                return gr.skip()
            raise
        return result if current() else gr.skip()

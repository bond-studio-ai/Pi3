import asyncio
import os
import runpy
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import gradio as gr
import numpy as np
from fastapi import Request
from gradio.data_classes import PredictBodyInternal
from PIL import Image

from pi3.models.pi3 import Pi3


class GalleryQueueTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # Exercise the queue used by the standalone demo without loading weights
        # or opening its public share link.
        with patch.object(Pi3, "from_pretrained"), patch.object(gr.Blocks, "launch", autospec=True) as launch:
            runpy.run_module("demo_gradio", run_name="__main__")
        demo = launch.call_args.args[0]
        self.addCleanup(demo.close)
        self.queue = demo._queue
        self.queue.set_server_app(demo.app)
        self.queue.start()
        self.addCleanup(self.queue._cancel_asyncio_tasks)
        self.addCleanup(self.queue.close)
        self.functions = {fn.api_name: fn for fn in demo.fns.values()}
        self.module = self.functions["gradio_demo"].fn.__globals__
        self.completed = {}

        workspace = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(workspace.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(workspace.name)
        upload = self.functions["update_gallery_on_upload"]
        cache = next(component.GRADIO_CACHE for component in upload.inputs if isinstance(component, gr.File))
        source = tempfile.TemporaryDirectory(dir=cache)
        self.addCleanup(source.cleanup)
        self.image = Path(source.name) / "view.png"
        Image.new("RGB", (4, 4)).save(self.image)

    async def enqueue(self, name, inputs, session="demo"):
        fn = self.functions[name]
        # Use the original positional HTTP arguments without hidden placeholders.
        self.assertEqual(len(fn.inputs), len(inputs))
        request = Request({
            "type": "http", "method": "POST", "scheme": "http", "server": ("test", 80),
            "path": "/gradio_api/queue/join", "headers": [], "query_string": b"",
        })
        body = PredictBodyInternal(fn_index=fn._id, session_hash=session, data=inputs)
        ok, event, _ = await self.queue.push(body, request, None)
        self.assertTrue(ok)
        return event

    async def result(self, event, session="demo"):
        async def wait():
            messages = self.queue.pending_messages_per_session[session]
            while event not in self.completed:
                while not messages.empty():
                    message = messages.get_nowait()
                    if message.msg.value == "process_completed":
                        self.completed[message.event_id] = message
                await asyncio.sleep(0.01)
            return self.completed.pop(event)
        return await asyncio.wait_for(wait(), timeout=15)

    async def upload(self, session="demo"):
        file = {"path": str(self.image), "meta": {"_type": "gradio.FileData"}}
        event = await self.enqueue("update_gallery_on_upload_1", [None, [file], None], session)
        message = await self.result(event, session)
        self.assertTrue(message.success)
        self.assertEqual(len(message.output["data"]), 4)
        return message.output["data"][1]

    def predictions(self, value):
        return {key: np.array([value]) for key in ("points", "camera_poses", "conf", "images")}

    def scene(self, predictions, **settings):
        scene = Mock()
        scene.export.side_effect = lambda file_obj: Path(file_obj).write_bytes(predictions["images"].tobytes())
        return scene

    async def test_cancelled_inference_keeps_its_files_until_worker_exit(self):
        from demo_session import DemoSession, Reconstruction

        session = DemoSession()
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()
        directory = "temporary_upload"
        Path(directory).mkdir()

        def hold(directory, *settings):
            entered.set()
            if not release.wait(10):
                raise TimeoutError("test did not release model")
            if Path(directory).exists():
                finished.set()
            return Reconstruction("model.glb", "done", "All", ["All"])

        await session.prepare(lambda: (None, directory, ["image.png"], "ready"))
        job = asyncio.create_task(session.reconstruct(hold, directory, 20, "All", True))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 5))
            job.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await job
            session.clear()
            self.assertTrue(Path(directory).exists())
        finally:
            release.set()
        self.assertTrue(await asyncio.to_thread(finished.wait, 5))

        async def wait_for_cleanup():
            while Path(directory).exists():
                await asyncio.sleep(0.01)

        await asyncio.wait_for(wait_for_cleanup(), 5)

    async def test_empty_video_cannot_install_an_unusable_gallery(self):
        with patch.object(self.module["cv2"], "VideoCapture") as video:
            video.return_value.get.return_value = 0
            video.return_value.read.return_value = (False, None)
            _, directory, images, message = self.module["update_gallery_on_upload"]("empty.mp4", None)
            self.assertIsNone(directory)
            self.assertIsNone(images)
            self.assertIn("No frames", message)
            self.assertFalse(list(Path.cwd().glob("input_images_*")))
            video.return_value.release.assert_called_once()

    async def test_replacing_or_clearing_gallery_invalidates_held_inference(self):
        for replace in ("upload", "clear"):
            with self.subTest(replace=replace):
                entered, release = threading.Event(), threading.Event()

                def run(*args):
                    entered.set()
                    if not release.wait(10):
                        raise TimeoutError("test did not release model")
                    return self.predictions(1)

                with patch.dict(self.module, run_model=run, predictions_to_glb=self.scene):
                    target = await self.upload()
                    inference = await self.enqueue("gradio_demo", [target, 20, "All", True])
                    try:
                        self.assertTrue(await asyncio.to_thread(entered.wait, 5))
                        if replace == "upload":
                            new_target = await self.upload()
                            self.assertNotEqual(target, new_target)
                        else:
                            clear = await self.enqueue(False, [])
                            self.assertTrue((await self.result(clear)).success)
                        self.assertTrue(Path(target).exists())
                    finally:
                        release.set()
                    result = await self.result(inference)
                    self.assertTrue(result.success, result.output)
                    self.assertEqual(result.output["data"], [gr.skip()] * 3)
                    self.assertFalse(Path(target).exists())

    async def test_submit_chain_cannot_start_inference_on_a_replacement(self):
        first = await self.upload()
        await self.result(await self.enqueue("clear_fields", []))
        second = await self.upload()
        self.assertNotEqual(first, second)
        loading = await self.result(await self.enqueue("update_log", []))
        self.assertEqual(loading.output["data"], [gr.skip()])
        with patch.dict(self.module, run_model=Mock(side_effect=AssertionError("stale inference ran"))):
            result = await self.result(await self.enqueue("gradio_demo", [second, 20, "All", True]))
        self.assertTrue(result.success)
        self.assertEqual(result.output["data"], [gr.skip()] * 3)

    async def test_example_gallery_replaces_a_render_in_progress(self):
        entered, release = threading.Event(), threading.Event()

        def render(predictions, **settings):
            if settings["conf_thres"] == 30:
                entered.set()
                if not release.wait(10):
                    raise TimeoutError("test did not release renderer")
            return self.scene(predictions)

        with patch.dict(self.module, run_model=Mock(return_value=self.predictions(1)), predictions_to_glb=render):
            target = await self.upload()
            self.assertTrue((await self.result(await self.enqueue("gradio_demo", [target, 20, "All", True]))).success)
            rendering = await self.enqueue("update_visualization", [target, 30, "All", True, "False"])
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 5))
                example = await self.result(await self.enqueue("load_example", [0]))
                video, interval, *_ = [component["value"] for component in example.output["data"]]
                prepared = await self.result(await self.enqueue("update_gallery_on_upload", [video, None, interval]))
                self.assertTrue(prepared.success, prepared.output)
                self.assertNotEqual(prepared.output["data"][1], target)
                self.assertTrue(prepared.output["data"][2])
            finally:
                release.set()
            result = await self.result(rendering)
            self.assertEqual(result.output["data"], [gr.skip(), gr.skip()])

    async def test_direct_api_accepts_existing_directories_without_owning_them(self):
        # The hidden target textbox is a public string parameter. API callers
        # can reuse previously saved predictions without uploading new images.
        with patch.dict(self.module, predictions_to_glb=self.scene):
            owned = await self.upload(session="other")
            for directory in ("gallery_a", "gallery_b"):
                Path(directory).mkdir()
                np.savez(Path(directory) / "predictions.npz", **self.predictions(7))
                event = await self.enqueue("update_visualization", [directory, 30, "All", False, "False"])
                self.assertTrue((await self.result(event)).output["data"][0])
            self.assertTrue((await self.result(await self.enqueue(False, []))).success)
            for directory in ("gallery_a", "gallery_b", owned):
                self.assertTrue(Path(directory).is_dir())

    async def test_late_controls_use_new_predictions_and_failed_retry_keeps_input(self):
        entered, release = threading.Event(), threading.Event()
        attempts = iter((1, None, 3))

        def run(*args):
            entered.set()
            if not release.wait(10):
                raise TimeoutError("test did not release model")
            value = next(attempts)
            if value is None:
                raise gr.Error("model failed", print_exception=False)
            return self.predictions(value)

        render = Mock(side_effect=self.scene)
        with patch.dict(self.module, run_model=run, predictions_to_glb=render):
            target = await self.upload()
            settings = [target, 30, "All", False, "False"]
            early = await self.result(await self.enqueue("update_visualization", settings))
            self.assertIsNone(early.output["data"][0])

            # An automatic control callback can arrive while inference is running.
            inferred = await self.enqueue("gradio_demo", [target, 20, "All", True])
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 5))
                control = await self.enqueue("update_visualization", settings)
                async def wait_for_control():
                    while self.queue.event_analytics[control]["status"] != "processing":
                        await asyncio.sleep(0.01)
                await asyncio.wait_for(wait_for_control(), 5)
            finally:
                release.set()
            done = await self.result(inferred)
            self.assertTrue(done.success, done.output)
            self.assertEqual(done.output["data"][:2], [gr.skip()] * 2)
            self.assertNotIn("value", done.output["data"][2])
            self.assertTrue((await self.result(control)).success)
            cached = await self.result(await self.enqueue("update_visualization", settings))
            old_model = Path(cached.output["data"][0]["path"])
            self.assertEqual(render.call_count, 2)

            failed = await self.result(await self.enqueue("gradio_demo", [target, 20, "All", True]))
            self.assertFalse(failed.success)
            self.assertIsNone((await self.result(await self.enqueue("update_visualization", settings))).output["data"][0])
            self.assertTrue((await self.result(await self.enqueue("gradio_demo", [target, 20, "All", True]))).success)
            updated = await self.result(await self.enqueue("update_visualization", settings))
            self.assertNotEqual(old_model.read_bytes(), Path(updated.output["data"][0]["path"]).read_bytes())
            flag = await self.result(await self.enqueue("update_visualization", [*settings[:-1], "True"]))
            self.assertIsNone(flag.output["data"][0])
            (Path(target) / "predictions.npz").unlink()
            missing = await self.result(await self.enqueue("update_visualization", settings))
            self.assertIsNone(missing.output["data"][0])

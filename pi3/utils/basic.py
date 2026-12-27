import os
import os.path as osp
import math
import cv2
from PIL import Image
import torch
from torchvision import transforms
from plyfile import PlyData, PlyElement
import numpy as np


def _read_frames(path, interval, verbose):
    """Keep the original row number even when a sampled image cannot be decoded."""
    if interval < 1:
        raise ValueError("The sampling interval must be positive.")

    frames = []
    if osp.isdir(path):
        names = sorted(name for name in os.listdir(path) if name.lower().endswith((".png", ".jpg", ".jpeg")))
        for index in range(0, len(names), interval):
            try:
                with Image.open(osp.join(path, names[index])) as image:
                    frames.append((index, image.convert("RGB")))
            except (OSError, SyntaxError, ValueError) as error:
                if verbose:
                    print(f"Could not load image {names[index]}: {error}")
        return frames, len(names)

    if not os.fspath(path).lower().endswith(".mp4"):
        raise ValueError(f"Expected an image directory or an .mp4 file: {path}")

    capture = cv2.VideoCapture(os.fspath(path))
    count = 0
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open video file: {path}")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if count % interval == 0:
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                frames.append((count, image))
            count += 1
    finally:
        capture.release()
    return frames, count


def _target_size(size, pixel_limit):
    width, height = size
    scale = math.sqrt(pixel_limit / (width * height))
    cols, rows = round(width * scale / 14), round(height * scale / 14)
    while (cols * 14) * (rows * 14) > pixel_limit:
        if cols / rows > width / height:
            cols -= 1
        else:
            rows -= 1
    return max(1, cols) * 14, max(1, rows) * 14


def _load_images(path, interval, pixel_limit, verbose):
    frames, count = _read_frames(path, interval, verbose)
    if not frames:
        return torch.empty(0), [], count

    target = _target_size(frames[0][1].size, pixel_limit)
    if verbose:
        print(f"Resizing {len(frames)} frames to {target}")
    to_tensor = transforms.ToTensor()
    tensors = []
    retained = []
    for index, image in frames:
        try:
            resized = image.resize(target, Image.Resampling.LANCZOS)
            tensor = to_tensor(resized)
        except (OSError, ValueError) as error:
            if verbose:
                print(f"Could not process frame {index}: {error}")
            continue
        tensors.append(tensor)
        retained.append((index, image.size))

    images = torch.stack(tensors) if tensors else torch.empty(0)
    return images, retained, count


def load_images_as_tensor(path="data/truck", interval=1, PIXEL_LIMIT=255000, verbose=True):
    """Return a uniform [N, 3, H, W] batch, or an empty tensor if no frames are usable."""
    images, _, _ = _load_images(path, interval, PIXEL_LIMIT, verbose)
    return images


def _resize_depth(depth, size):
    # Nearest-neighbor interpolation preserves discontinuities between surfaces.
    resized = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST)
    resized[~np.isfinite(resized) | (resized <= 0)] = 0
    return torch.from_numpy(resized)


def load_multimodal_data(path="data/truck", conditions=None, interval=1, PIXEL_LIMIT=255000, verbose=True, device='cpu'):
    """Return (images, conditions) with matching batch and sampled frame axes.

    Each supplied array must have one row per original frame, including skipped
    files in sorted directory order. Poses are 4x4, intrinsics are 3x3, and
    depths are HxW per frame. Absent conditions are returned as None.
    Raises ValueError if there are no usable frames or a row count differs.
    """
    images, retained, count = _load_images(path, interval, PIXEL_LIMIT, verbose)
    if not retained:
        raise ValueError(f"No usable frames in {path}")

    conditions = {} if conditions is None else conditions
    poses = conditions.get("poses")
    depths = conditions.get("depths")
    intrinsics = conditions.get("intrinsics")
    for key, values in (("poses", poses), ("depths", depths), ("intrinsics", intrinsics)):
        if values is not None and (values.ndim == 0 or len(values) != count):
            raise ValueError(f"Expected {count} rows for {key}, got shape {values.shape}")

    indices = [index for index, _ in retained]
    height, width = images.shape[-2:]
    result = {"poses": None, "depths": None, "intrinsics": None}
    if poses is not None:
        result["poses"] = torch.from_numpy(poses[indices]).float()[None].to(device)

    if depths is not None:
        maps = [_resize_depth(depths[index], (width, height)) for index in indices]
        result["depths"] = torch.stack(maps)[None].to(device)

    if intrinsics is not None:
        # Advanced indexing creates a copy, so scaling cannot mutate the input.
        cameras = intrinsics[indices].astype(np.float32, copy=False)
        sizes = np.array([size for _, size in retained])
        scales = np.array([width, height]) / sizes
        cameras[:, 0, (0, 2)] *= scales[:, 0, None]
        cameras[:, 1, (1, 2)] *= scales[:, 1, None]
        result["intrinsics"] = torch.from_numpy(cameras)[None].to(device)

    return images[None].to(device), result


def tensor_to_pil(tensor):
    """
    Converts a PyTorch tensor to a PIL image. Automatically moves the channel dimension 
    (if it has size 3) to the last axis before converting.

    Args:
        tensor (torch.Tensor): Input tensor. Expected shape can be [C, H, W], [H, W, C], or [H, W].
    
    Returns:
        PIL.Image: The converted PIL image.
    """
    if torch.is_tensor(tensor):
        array = tensor.detach().cpu().numpy()
    else:
        array = tensor

    return array_to_pil(array)


def array_to_pil(array):
    """
    Converts a NumPy array to a PIL image. Automatically:
        - Squeezes dimensions of size 1.
        - Moves the channel dimension (if it has size 3) to the last axis.
    
    Args:
        array (np.ndarray): Input array. Expected shape can be [C, H, W], [H, W, C], or [H, W].
    
    Returns:
        PIL.Image: The converted PIL image.
    """
    # Remove singleton dimensions
    array = np.squeeze(array)
    
    # Ensure the array has the channel dimension as the last axis
    if array.ndim == 3 and array.shape[0] == 3:  # If the channel is the first axis
        array = np.transpose(array, (1, 2, 0))  # Move channel to the last axis
    
    # Handle single-channel grayscale images
    if array.ndim == 2:  # [H, W]
        return Image.fromarray((array * 255).astype(np.uint8), mode="L")
    elif array.ndim == 3 and array.shape[2] == 3:  # [H, W, C] with 3 channels
        return Image.fromarray((array * 255).astype(np.uint8), mode="RGB")
    else:
        raise ValueError(f"Unsupported array shape for PIL conversion: {array.shape}")


def rotate_target_dim_to_last_axis(x, target_dim=3):
    shape = x.shape
    axis_to_move = -1
    # Iterate backwards to find the first occurrence from the end 
    # (which corresponds to the last dimension of size 3 in the original order).
    for i in range(len(shape) - 1, -1, -1):
        if shape[i] == target_dim:
            axis_to_move = i
            break

    # 2. If the axis is found and it's not already in the last position, move it.
    if axis_to_move != -1 and axis_to_move != len(shape) - 1:
        # Create the new dimension order.
        dims_order = list(range(len(shape)))
        dims_order.pop(axis_to_move)
        dims_order.append(axis_to_move)
        
        # Use permute to reorder the dimensions.
        ret = x.transpose(*dims_order)
    else:
        ret = x

    return ret


def write_ply(
    xyz,
    rgb=None,
    path='output.ply',
) -> None:
    if torch.is_tensor(xyz):
        xyz = xyz.detach().cpu().numpy()

    if torch.is_tensor(rgb):
        rgb = rgb.detach().cpu().numpy()

    if rgb is not None and rgb.max() > 1:
        rgb = rgb / 255.

    xyz = rotate_target_dim_to_last_axis(xyz, 3)
    xyz = xyz.reshape(-1, 3)

    if rgb is not None:
        rgb = rotate_target_dim_to_last_axis(rgb, 3)
        rgb = rgb.reshape(-1, 3)
    
    if rgb is None:
        min_coord = np.min(xyz, axis=0)
        max_coord = np.max(xyz, axis=0)
        normalized_coord = (xyz - min_coord) / (max_coord - min_coord + 1e-8)
        
        hue = 0.7 * normalized_coord[:,0] + 0.2 * normalized_coord[:,1] + 0.1 * normalized_coord[:,2]
        hsv = np.stack([hue, 0.9*np.ones_like(hue), 0.8*np.ones_like(hue)], axis=1)

        c = hsv[:,2:] * hsv[:,1:2]
        x = c * (1 - np.abs( (hsv[:,0:1]*6) % 2 - 1 ))
        m = hsv[:,2:] - c
        
        rgb = np.zeros_like(hsv)
        cond = (0 <= hsv[:,0]*6%6) & (hsv[:,0]*6%6 < 1)
        rgb[cond] = np.hstack([c[cond], x[cond], np.zeros_like(x[cond])])
        cond = (1 <= hsv[:,0]*6%6) & (hsv[:,0]*6%6 < 2)
        rgb[cond] = np.hstack([x[cond], c[cond], np.zeros_like(x[cond])])
        cond = (2 <= hsv[:,0]*6%6) & (hsv[:,0]*6%6 < 3)
        rgb[cond] = np.hstack([np.zeros_like(x[cond]), c[cond], x[cond]])
        cond = (3 <= hsv[:,0]*6%6) & (hsv[:,0]*6%6 < 4)
        rgb[cond] = np.hstack([np.zeros_like(x[cond]), x[cond], c[cond]])
        cond = (4 <= hsv[:,0]*6%6) & (hsv[:,0]*6%6 < 5)
        rgb[cond] = np.hstack([x[cond], np.zeros_like(x[cond]), c[cond]])
        cond = (5 <= hsv[:,0]*6%6) & (hsv[:,0]*6%6 < 6)
        rgb[cond] = np.hstack([c[cond], np.zeros_like(x[cond]), x[cond]])
        rgb = (rgb + m)

    dtype = [
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
        ("nx", "f4"),
        ("ny", "f4"),
        ("nz", "f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ]
    normals = np.zeros_like(xyz)
    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb * 255), axis=1)
    elements[:] = list(map(tuple, attributes))
    vertex_element = PlyElement.describe(elements, "vertex")
    ply_data = PlyData([vertex_element])
    ply_data.write(path)

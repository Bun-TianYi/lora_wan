import csv
import os
import glob
import av
import imageio
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from torchvision.datasets.folder import IMG_EXTENSIONS, pil_loader
from diffsynth import WanVideoPipeline, ModelManager, load_state_dict, save_video
import decord
from decord import VideoReader, cpu
import tqdm
import video_transforms
from utils import center_crop_arr
import time
import json
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from einops import rearrange
import signal

# burget_resolution = [512,]

def load_infer_video(video_path, num_frames=16, frame_interval=1):
    """Load video for inference."""
    container = VideoReader(video_path, ctx=cpu(0))
    decord.bridge.set_bridge('torch')
    total_frames = len(container)
    start_frame_ind, end_frame_ind = 0, total_frames - 1
    if total_frames < num_frames * frame_interval:
        raise ValueError(f"{video_path} has not enough frames.")
    frame_indice = np.linspace(
        start_frame_ind, end_frame_ind, num_frames, dtype=int
    )
    video_tensor = container.get_batch(frame_indice)
    # video_tensor = video_tensor.permute(0, 3, 1, 2)  # TCHW
    # transforms = get_transforms_video()
    # video_tensor = transforms(video_tensor)  # T C H W
    return video_tensor

def save_video_from_tensor(video_tensor, save_path, fps=16, quality=5):
    # video_tensor = video_tensor[0]
    video_tensor = rearrange(video_tensor, "C T H W -> T H W C")
    video_tensor = (
        ((video_tensor.float() + 1) * 127.5).clip(0, 255).cpu().numpy().astype(np.uint8)
    )
    # video_tensor = video_tensor.permute(0, 2, 3, 1)
    imageio.mimwrite(
        save_path,
        video_tensor,
        fps=fps,
        quality=quality,
        macro_block_size=None,
    )

class TimeoutError(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutError("操作序号超时！")



def get_transforms_video(resolution=720):
    transform_video = transforms.Compose(
        [
            video_transforms.ToTensorVideo(),  # TCHW
            # video_transforms.RandomHorizontalFlipVideo(),
            video_transforms.UCFCenterCropVideo(resolution),
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True
            ),
        ]
    )
    return transform_video


def get_transforms_image(image_size=256):
    transform = transforms.Compose(
        [
            transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True
            ),
        ]
    )
    return transform


class DatasetFromCSV(torch.utils.data.Dataset):
    """load video according to the csv file.

    Args:
        target_video_len (int): the number of video frames will be load.
        align_transform (callable): Align different videos in a specified size.
        temporal_sample (callable): Sample the target length of a video.
    """

    def __init__(
        self,
        csv_path,
        num_frames=16,
        frame_interval=1,
        transform=None,
        root=None,
    ):
        video_samples = []

        with open(csv_path, "r") as f:
            reader = csv.reader(f)
            csv_list = list(reader)
        for vid in csv_list[1:]:  # no csv head
            vid_name = vid[0]
            vid_path = os.path.join(root, vid_name)
            vid_caption = vid[1]
            if os.path.exists(vid_path):
                video_samples.append([vid_path, vid_caption])
        self.samples = video_samples

        self.is_video = True
        self.transform = transform
        self.num_frames = num_frames
        self.frame_interval = frame_interval
        self.temporal_sample = video_transforms.TemporalRandomCrop(
            num_frames * frame_interval
        )
        self.root = root
    def av_read_video(self, video_path,frame_indice=None):
        container = VideoReader(video_path,ctx=cpu(0))
        decord.bridge.set_bridge('torch')
        total_frames = len(container)
        if frame_indice is None:
            start_frame_ind, end_frame_ind = self.temporal_sample(total_frames)
            assert (
                end_frame_ind - start_frame_ind >= self.num_frames
            ), f"{video_path} with has not enough frames."
            frame_indice = np.linspace(
                start_frame_ind, end_frame_ind - 1, self.num_frames, dtype=int
            )
        video_tensor = container.get_batch(frame_indice)
        video_tensor = video_tensor.permute(0, 3, 1, 2)  # TCHW
        return video_tensor, frame_indice

    def getitem(self, index):
        # b = time.time()
        sample = self.samples[index]
        path = sample[0]
        text = sample[1]
        degrade_path = path.replace("video/", "degraded_videos/")
        if self.is_video:
            is_exit = os.path.exists(path)
            is_degrade_exit = os.path.exists(degrade_path)
            if is_exit and is_degrade_exit:
                vframes,frame_indice = self.av_read_video(video_path=path)
                dvframes,_ = self.av_read_video(video_path=degrade_path,frame_indice=frame_indice)
                # total_frames = total_frames = min((len(vframes),len(dvframes)))
            else:
                raise Exception(f"{path}视频无法打开")

            # Sampling video frames


            video = vframes
            dvideo = dvframes
            video = self.transform(video)  # T C H W
            dvideo = self.transform(dvideo)

        # TCHW -> CTHW
        video = video.permute(1, 0, 2, 3)
        dvideo = dvideo.permute(1, 0, 2, 3)
        # print(path + "数据读取完毕")
        # c = time.time()
        # print(f"av_read_video time: {abs(c-b)}, {torch.norm(video-dvideo,p=2)}")
        # save_video_from_tensor(video, "video_show.mp4")
        # save_video_from_tensor(dvideo, "video_show_d.mp4")
        return {"video": video,"dvideo": dvideo,"prompt": text,"path":path}
    

    def __getitem__(self, index):
        # return self.getitem(index)
        # return self.getitem(index)
        for _ in range(10):
            try:
                # signal.signal(signal.SIGALRM, timeout_handler)
                # signal.alarm(5)  # 设置超时时间为10秒
                return self.getitem(index)
            except (Exception) as e:
                # signal.alarm(0)
                print(e) 
                index = np.random.randint(len(self))
        raise RuntimeError("Too many bad data.")

    def __len__(self):
        return len(self.samples)


if __name__ == "__main__":
    data_path = "/home/yejingfeng/project/dataset/data/train/OpenVid-1M.csv"
    root = "/home/yejingfeng/project/dataset/video"
    dataset = DatasetFromCSV(
        data_path,
        transform=get_transforms_video(),
        num_frames=16,
        frame_interval=3,
        root=root,
    )
    # ll = dataset.__getitem__(5)
    sampler = DistributedSampler(dataset, num_replicas=1, rank=0, shuffle=False, seed=1)
    loader = DataLoader(
        dataset,
        batch_size=1,
        persistent_workers=True,
        shuffle=False,
        # sampler=sampler,
        num_workers=64,
        pin_memory=True,
        drop_last=True,
    )
    # batch = dataset.__getitem__(5)
    # for i in range(len(dataset)):
    #     a = time.time()
    #     batch = dataset.__getitem__(i)
    #     print(batch["path"][0])
    #     b = time.time()
    #     print(f"getitem time: {abs(b-a)}")

    # a = time.time()
    # for batch in loader:
    #     b = time.time()
    #     print(f"batch time: {abs(b-a)}") 
    #     print(batch["prompt"][0])
    #     a = time.time()

    device = "cuda:0"
    text_encoder_path = "/home/yejingfeng/project/huggingface/hub/models--Wan-AI--Wan2.1-T2V-14B/snapshots/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4/models_t5_umt5-xxl-enc-bf16.pth"
    vae_path = "/home/yejingfeng/project/huggingface/hub/models--Wan-AI--Wan2.1-T2V-14B/snapshots/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4/Wan2.1_VAE.pth"
    model_path = [text_encoder_path, vae_path]
    model_manager = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
    model_manager.load_models(model_path)
    pipe = WanVideoPipeline.from_model_manager(model_manager)
    pipe.requires_grad_(False)
    pipe.eval()
    pipe.device = device
    pipe = pipe.to(device)
    tiler_kwargs = {
        "tiled": False,
        "tile_size": (34,34),
        "tile_stride": (18,16),
    }

    for batch in tqdm.tqdm(loader):
        text, video, dvideo, path = batch["prompt"][0], batch["video"],batch["dvideo"], batch["path"][0]
        path = path.replace("/video/", "/tensor/")
        video = video.to(dtype=pipe.torch_dtype, device=pipe.device)
        dvideo = dvideo.to(dtype=pipe.torch_dtype, device=pipe.device)
        # save_video_from_tensor(video, "video_show.mp4", fps=16, quality=5)
        pipe.device = device
        if video is not None:
            # prompt
            prompt_emb = pipe.encode_prompt(text)
            # video
            sum_video = torch.concat([video, dvideo], dim=0)
            latents = pipe.encode_video(sum_video, **tiler_kwargs)
            hlatents = latents[0:1]
            dlatents = latents[1:]
            # image
            data = {
                "latents": hlatents,
                "dlatents": dlatents,
                "prompt_emb": prompt_emb,
            }
            # print(path + "以保存")
            torch.save(data, path + ".tensors.pth")

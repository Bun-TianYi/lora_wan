
CUDA_VISIBLE_DEVICES = 0
import torch, os, imageio, argparse
from torchvision.transforms import v2
from einops import rearrange
import lightning as pl
import pandas as pd
from diffsynth import WanVideoPipeline, ModelManager, load_state_dict, save_video
from peft import LoraConfig, inject_adapter_in_model
import torchvision
from PIL import Image
import numpy as np
import glob
from lightning.pytorch.strategies import DeepSpeedStrategy
from deepspeed.ops.adam import DeepSpeedCPUAdam
import sys

sys.path.append(os.getcwd())
from openvid import utils
from openvid.openvid_dataset import (
    DatasetFromCSV,
    get_transforms_image,
    get_transforms_video,
    load_infer_video,
)
from openvid.utils import prepare_dataloader, ProcessGroup, create_logger
from openvid.acceleration.parallel_states import (
    get_data_parallel_group,
    set_data_parallel_group,
    set_sequence_parallel_group,
)



def save_video_from_tensor(video_tensor, save_path, fps=16, quality=5):
    video_tensor = video_tensor[0]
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

class LightningModelForDataProcess(pl.LightningModule):
    def __init__(
        self,
        text_encoder_path,
        vae_path,
        image_encoder_path=None,
        tiled=False,
        tile_size=(34, 34),
        tile_stride=(18, 16),
    ):
        super().__init__()
        model_path = [text_encoder_path, vae_path]
        if image_encoder_path is not None:
            model_path.append(image_encoder_path)
        model_manager = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
        model_manager.load_models(model_path)
        self.pipe = WanVideoPipeline.from_model_manager(model_manager)

        self.tiler_kwargs = {
            "tiled": tiled,
            "tile_size": tile_size,
            "tile_stride": tile_stride,
        }

    def test_step(self, batch, batch_idx):
        prompt, video, dvideo, path = batch["prompt"][0], batch["video"],batch["dvideo"], batch["path"][0]
        print ("接受到数据")
        path = path.replace("/video/", "/tensor/")
        video = video.to(dtype=self.pipe.torch_dtype, device=self.pipe.device)
        dvideo = dvideo.to(dtype=self.pipe.torch_dtype, device=self.pipe.device)
        # save_video_from_tensor(video, "video_show.mp4", fps=16, quality=5)
        self.pipe.device = self.device
        if video is not None:
            # prompt
            prompt_emb = self.pipe.encode_prompt(prompt)
            # video
            sum_video = torch.concat([video, dvideo], dim=0)
            latents = self.pipe.encode_video(sum_video, **self.tiler_kwargs)

            hlatents = latents[0:1]
            dlatents = latents[1:]
            # image
            data = {
                "latents": hlatents,
                "dlatents": dlatents,
                "prompt_emb": prompt_emb,
            }
            print(path + "以保存")
            torch.save(data, path + ".tensors.pth")


class LightningModelForTrain(pl.LightningModule):
    def __init__(
        self,
        dit_path,
        learning_rate=1e-5,
        lora_rank=4,
        lora_alpha=4,
        train_architecture="lora",
        lora_target_modules="q,k,v,o,ffn.0,ffn.2",
        init_lora_weights="kaiming",
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        pretrained_lora_path=None,
        args=None,
    ):
        super().__init__()
        model_manager = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
        if os.path.isfile(dit_path):
            model_manager.load_models([dit_path])
        elif os.path.isdir(dit_path):
            temp = []
            # extensions = ["*.safetensors", "*.pth"]
            # for ext in extensions:
            #     # 匹配文件夹中所有符合格式的文件
            #     temp.extend(glob.glob(os.path.join(dit_path, ext)))
            # dit_path = temp
            temp.extend([glob.glob(os.path.join(dit_path, "*.safetensors"))])
            temp.extend(glob.glob(os.path.join(dit_path, "*.pth")))
            dit_path = temp
            model_manager.load_models(dit_path,device="cpu")
        else:
            dit_path = dit_path.split(",")
            model_manager.load_models([dit_path])

        self.pipe = WanVideoPipeline.from_model_manager(model_manager)
        self.pipe.scheduler.set_timesteps(1000, training=True)
        self.freeze_parameters()
        if train_architecture == "lora":
            self.add_lora_to_model(
                self.pipe.denoising_model(),
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                lora_target_modules=lora_target_modules,
                init_lora_weights=init_lora_weights,
                pretrained_lora_path=pretrained_lora_path,
            )
        else:
            self.pipe.denoising_model().requires_grad_(True)
        self.tiler_kwargs = {
        "tiled": False,
        "tile_size": (34,34),
        "tile_stride": (18,16),
        }
        self.learning_rate = learning_rate
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload

    def freeze_parameters(self):
        # Freeze parameters
        self.pipe.requires_grad_(False)
        self.pipe.eval()
        self.pipe.denoising_model().train()

    def add_lora_to_model(
        self,
        model,
        lora_rank=4,
        lora_alpha=4,
        lora_target_modules="q,k,v,o,ffn.0,ffn.2",
        init_lora_weights="kaiming",
        pretrained_lora_path=None,
        state_dict_converter=None,
    ):
        # Add LoRA to UNet
        self.lora_alpha = lora_alpha
        if init_lora_weights == "kaiming":
            init_lora_weights = True

        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            init_lora_weights=init_lora_weights,
            target_modules=lora_target_modules.split(","),
        )
        model = inject_adapter_in_model(lora_config, model)
        for param in model.parameters():
            # Upcast LoRA parameters into fp32
            if param.requires_grad:
                param.data = param.to(torch.float32)

        # Lora pretrained lora weights
        if pretrained_lora_path is not None:
            state_dict = load_state_dict(pretrained_lora_path)
            if state_dict_converter is not None:
                state_dict = state_dict_converter(state_dict)
            missing_keys, unexpected_keys = model.load_state_dict(
                state_dict, strict=False
            )
            all_keys = [i for i, _ in model.named_parameters()]
            num_updated_keys = len(all_keys) - len(missing_keys)
            num_unexpected_keys = len(unexpected_keys)
            print(
                f"{num_updated_keys} parameters are loaded from {pretrained_lora_path}. {num_unexpected_keys} parameters are unexpected."
            )
    

    def training_step(self, batch, batch_idx):
        # Data
        video = batch["video"].to(dtype=self.pipe.torch_dtype,device=self.device)
        dvideo = batch["dvideo"].to(dtype=self.pipe.torch_dtype,device=self.device)
        text = batch["prompt"][0]
        self.pipe.device = self.device
        # self.pipe.vae = self.pipe.vae.to(self.device)
        # self.pipe.text_encoder = self.pipe.text_encoder.to(self.device)
        prompt_emb = self.pipe.encode_prompt(text)
        sum_video = torch.concat([video, dvideo], dim=0)
        latents = self.pipe.encode_video(sum_video,**self.tiler_kwargs)
        hlatents = latents[0:1]
        dlatents = latents[1:]
        # self.pipe.vae.to("cpu")
        # self.pipe.text_encoder.to("cpu")
        # torch.cuda.empty_cache()
        # Loss
        noise = torch.randn_like(hlatents)
        timestep_id = torch.randint(0, self.pipe.scheduler.num_train_timesteps, (1,))
        timestep = self.pipe.scheduler.timesteps[timestep_id].to(
            dtype=self.pipe.torch_dtype, device=self.pipe.device
        )
        extra_input = self.pipe.prepare_extra_input(hlatents)
        noisy_latents = self.pipe.scheduler.add_noise(dlatents, noise, timestep)
        training_target = self.pipe.scheduler.training_target(hlatents, noise, timestep)

        # Compute loss
        noise_pred = self.pipe.denoising_model()(
            noisy_latents,
            timestep=timestep,
            **prompt_emb,
            **extra_input,
            # **image_emb,
            use_gradient_checkpointing=self.use_gradient_checkpointing,
            use_gradient_checkpointing_offload=self.use_gradient_checkpointing_offload,
        )
        loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
        loss = loss * self.pipe.scheduler.training_weight(timestep)

        # Record log
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        trainable_modules = filter(
            lambda p: p.requires_grad, self.pipe.denoising_model().parameters()
        )
        # optimizer = DeepSpeedCPUAdam(trainable_modules, lr=self.learning_rate)
        optimizer = torch.optim.AdamW(trainable_modules, lr=self.learning_rate)
        return optimizer

    def on_save_checkpoint(self, checkpoint):
        checkpoint.clear()
        trainable_param_names = list(
            filter(
                lambda named_param: named_param[1].requires_grad,
                self.pipe.denoising_model().named_parameters(),
            )
        )
        trainable_param_names = set(
            [named_param[0] for named_param in trainable_param_names]
        )
        state_dict = self.pipe.denoising_model().state_dict()
        lora_state_dict = {}
        for name, param in state_dict.items():
            if name in trainable_param_names:
                lora_state_dict[name] = param
        checkpoint.update(lora_state_dict)


def parse_args():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument(
        "--task",
        type=str,
        default="train",
        # required=True,
        choices=["data_process", "train", "infer"],
        help="Task. `data_process` or `train` or `infer`.",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="/home/yejingfeng/project/dataset/data/train/OpenVid-1M.csv",
        # required=True,
        help="The path of the Dataset.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="./",
        help="Path to save the model.",
    )
    parser.add_argument(
        "--text_encoder_path",
        type=str,
        default="/home/yejingfeng/project/huggingface/hub/models--Wan-AI--Wan2.1-T2V-14B/snapshots/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4/models_t5_umt5-xxl-enc-bf16.pth",
        # default=None,
        help="Path of text encoder.",
    )
    parser.add_argument(
        "--image_encoder_path",
        type=str,
        default="/home/yejingfeng/project/huggingface/Wan2.1-I2V-14B-720P/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
        help="Path of image encoder.",
    )
    parser.add_argument(
        "--vae_path",
        type=str,
        default="/home/yejingfeng/project/huggingface/hub/models--Wan-AI--Wan2.1-T2V-14B/snapshots/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4/Wan2.1_VAE.pth",
        # default=None,
        help="Path of VAE.",
    )
    parser.add_argument(
        "--dit_path",
        type=str,
        default="/home/yejingfeng/project/huggingface/hub/models--Wan-AI--Wan2.1-T2V-14B/snapshots/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4",
        # default=None
        help="Path of DiT.",
    )
    parser.add_argument(
        "--tiled",
        default=False,
        action="store_true",
        help="Whether enable tile encode in VAE. This option can reduce VRAM required.",
    )
    parser.add_argument(
        "--tile_size_height",
        type=int,
        default=34,
        help="Tile size (height) in VAE.",
    )
    parser.add_argument(
        "--tile_size_width",
        type=int,
        default=34,
        help="Tile size (width) in VAE.",
    )
    parser.add_argument(
        "--tile_stride_height",
        type=int,
        default=18,
        help="Tile stride (height) in VAE.",
    )
    parser.add_argument(
        "--tile_stride_width",
        type=int,
        default=16,
        help="Tile stride (width) in VAE.",
    )
    parser.add_argument(
        "--steps_per_epoch",
        type=int,
        default=500,
        help="Number of steps per epoch.",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=33,
        help="Number of frames.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Image height.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=720,
        help="Image width.",
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=2,
        help="Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-6,
        help="Learning rate.",
    )
    parser.add_argument(
        "--accumulate_grad_batches",
        type=int,
        default=1,
        help="The number of batches in gradient accumulation.",
    )
    parser.add_argument(
        "--max_epochs",
        type=int,
        default=200,
        help="Number of epochs.",
    )
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        default="q,k,v,o,ffn.0,ffn.2",  # "q,k,v,o,ffn.0,ffn.2",
        help="Layers with LoRA modules.",
    )
    parser.add_argument(
        "--init_lora_weights",
        type=str,
        default="kaiming",
        choices=["gaussian", "kaiming"],
        help="The initializing method of LoRA weight.",
    )
    parser.add_argument(
        "--training_strategy",
        type=str,
        default="auto",
        choices=["auto", "deepspeed_stage_1", "deepspeed_stage_2", "deepspeed_stage_3"],
        help="Training strategy",
    )
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=128,
        help="The dimension of the LoRA update matrices.",
    )
    parser.add_argument(
        "--lora_alpha",
        type=float,
        default=256.0,
        help="The weight of the LoRA update matrices.",
    )
    parser.add_argument(
        "--use_gradient_checkpointing",
        default=True,
        action="store_true",
        help="Whether to use gradient checkpointing.",
    )
    parser.add_argument(
        "--use_gradient_checkpointing_offload",
        default=True,
        action="store_true",
        help="Whether to use gradient checkpointing offload.",
    )
    parser.add_argument(
        "--train_architecture",
        type=str,
        default="lora",
        choices=["lora", "full"],
        help="Model structure to train. LoRA training or full training.",
    )
    parser.add_argument(
        "--pretrained_lora_path",
        type=str,
        default="/home/yejingfeng/project/lightning_logs/version_5/checkpoints/epoch=0-step=6000.ckpt",
        help="Pretrained LoRA path. Required if the training is resumed.",
    )
    parser.add_argument(
        "--use_swanlab",
        default=False,
        action="store_true",
        help="Whether to use SwanLab logger.",
    )
    parser.add_argument(
        "--swanlab_mode",
        default=None,
        help="SwanLab mode (cloud or local).",
    )
    parser.add_argument(
        "--device",
        default="0,1",
        help="GPU设备编号",
    )
    parser.add_argument(
        "--video_save_path",
        default="test",
        help="视频保存编号",
    )
    parser.add_argument(
        "--image_path",
        default="/home/yejingfeng/project/17.jpg",
        help="测试用的图片",
    )
    args = parser.parse_args()
    return args


def data_process(args):
    dataset = DatasetFromCSV(
        args.dataset_path,
        # TODO: change transforms
        transform=(get_transforms_video(args.height)),
        num_frames=args.num_frames,
        frame_interval=3,
        root="/home/yejingfeng/project/dataset/video",
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        num_workers=args.dataloader_num_workers,
        shuffle=False,
        drop_last=True,
        pin_memory=True,
    )
    model = LightningModelForDataProcess(
        text_encoder_path=args.text_encoder_path,
        image_encoder_path=args.image_encoder_path,
        vae_path=args.vae_path,
        tiled=args.tiled,
        tile_size=(args.tile_size_height, args.tile_size_width),
        tile_stride=(args.tile_stride_height, args.tile_stride_width),
    )
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=[int(args.device)],
        default_root_dir=args.output_path,
    )
    trainer.test(model, dataloader)


def lora_wan_infer(args):
    model_manager = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
    dit_path = args.dit_path
    input_video = load_infer_video("/home/yejingfeng/project/openvid/sr_test.mp4",num_frames=49)
    
    if os.path.isfile(dit_path):
        model_manager.load_models([dit_path])
    elif os.path.isdir(dit_path):
        temp = []
        # extensions = ["*.safetensors", "*.pth"]
        # for ext in extensions:
        #     # 匹配文件夹中所有符合格式的文件
        #     temp.extend(glob.glob(os.path.join(dit_path, ext)))
        # dit_path = temp
        temp.extend([glob.glob(os.path.join(dit_path, "*.safetensors"))])
        temp.extend(glob.glob(os.path.join(dit_path, "*.pth")))
        dit_path = temp
        if args.image_encoder_path is not None and args.image_path is not None:
            dit_path.append(args.image_encoder_path)
            input_image = Image.open(args.image_path).convert("RGB")
        model_manager.load_models(dit_path)
    else:
        dit_path = dit_path.split(",")

        model_manager.load_models([dit_path])

    model_manager.load_lora(
        args.pretrained_lora_path,
        lora_alpha=2,
    )

    pipe = WanVideoPipeline.from_model_manager(
        model_manager, device=torch.device(f"cuda:{args.device}")
    )  # LoRA在推理的时候是以直接DIT直接加上改变量的形式进行工作的，因此pipe中并不存在LoRA的参数名字
    pipe.enable_vram_management(num_persistent_param_in_dit=None)

    a_prompt = "In the video, a woman wearing a white ballet costume is dancing ballet. Her expression is smiling and confident, and the background should be a wallpaper with tree branch texture. The style of the video is classical ballet scenes"
    n_prompt = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走，镜头移动，镜头放大，镜头缩小，镜头旋转，zoom in，zoom out，camera movement，camera tilting，camera panning"
    # device = torch.device(f"cuda:{args.device}")
    # pipe.to(device)
    video = pipe(
        input_video=input_video,
        prompt=a_prompt,
        negative_prompt=n_prompt,
        num_inference_steps=40,
        num_frames=49,
        seed=2025,
        height=args.height,
        width=args.width,
    )
    save_path = f"video_with_lora{args.video_save_path}.mp4"
    save_video(video, save_path, fps=16, quality=5)
    ll = 0


def train(args):
    # dataset = DatasetFromCSV(
    #     args.dataset_path,
    #     os.path.join(args.dataset_path, "metadata.csv"),
    #     steps_per_epoch=args.steps_per_epoch,
    # )
    dataset = DatasetFromCSV(
        args.dataset_path,
        # TODO: change transforms
        transform=(get_transforms_video()),
        num_frames=args.num_frames,
        frame_interval=3,
        root="/home/yejingfeng/project/dataset/video",
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        num_workers=args.dataloader_num_workers,
        shuffle=True,
        drop_last=True,
        pin_memory=True,
    )
    # dataloader = torch.dataloader(
    #     dataset,
    #     batch_size=1,
    #     num_workers=args.dataloader_num_workers,
    #     shuffle=True,
    #     drop_last=True,
    #     pin_memory=True,
    #     process_group=None,
    # )
    logger = create_logger(None)
    logger.info(f"Dataset contains {len(dataset):,} videos ({args.dataset_path})")
    model = LightningModelForTrain(
        dit_path=args.dit_path,
        learning_rate=args.learning_rate,
        train_architecture=args.train_architecture,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_target_modules=args.lora_target_modules,
        init_lora_weights=args.init_lora_weights,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        pretrained_lora_path=args.pretrained_lora_path,
        args = args
    )
    if args.use_swanlab:
        from swanlab.integration.pytorch_lightning import SwanLabLogger

        swanlab_config = {"UPPERFRAMEWORK": "DiffSynth-Studio"}
        swanlab_config.update(vars(args))
        swanlab_logger = SwanLabLogger(
            project="wan",
            name="wan",
            config=swanlab_config,
            mode=args.swanlab_mode,
            logdir=os.path.join(args.output_path, "swanlog"),
        )
        logger = [swanlab_logger]
    else:
        logger = None
    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu",
        devices=[int(args.device)],
        precision="bf16",
        strategy=args.training_strategy,
        # strategy=DeepSpeedStrategy(
        #     stage=3,
        #     offload_optimizer=True,
        #     offload_parameters=True,  # , allgather_bucket_size=1e3, reduce_bucket_size=1e3
        #     cpu_checkpointing=True,
        # ),
        default_root_dir=args.output_path,
        accumulate_grad_batches=args.accumulate_grad_batches,
        callbacks=[pl.pytorch.callbacks.ModelCheckpoint(every_n_train_steps=500,save_top_k=-1)],
        logger=logger,
    )
    trainer.fit(model, dataloader)


if __name__ == "__main__":
    # torch.cuda.set_device(0)
    # CUDA_VISIBLE_DEVICES = 0
    # import torch.multiprocessing as mp
    # mp.set_start_method('spawn')
    args = parse_args()
    # args.task = "infer"
    if args.task == "data_process":
        args.device = "0"
        data_process(args)
    elif args.task == "train":
        args.device = "0"
        args.pretrained_lora_path = None
        train(args)
    elif args.task == "infer":
        args.device = "0"
        lora_wan_infer(args)

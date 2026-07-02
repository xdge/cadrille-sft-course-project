import os
from functools import partial
from argparse import ArgumentParser

import torch
from torch.utils.data import ConcatDataset
from transformers import AutoProcessor, Trainer, TrainingArguments, TrainerCallback

from cadrille import Cadrille, collate
from dataset import Text2CADDataset, CadRecodeDataset


class PrintToFileCallback(TrainerCallback):
    def on_init_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            os.makedirs(args.logging_dir, exist_ok=True)

    def on_log(self, args, state, control, logs, **kwargs):
        if state.is_world_process_zero:
            with open(os.path.join(args.logging_dir, 'log.txt'), 'a') as f:
                f.write(str(logs) + '\n')


def infer_default_batch(mode: str, user_batch_size: int | None) -> tuple[int, int]:
    """Return per-device batch size and gradient accumulation.

    Defaults keep the effective batch close to 32 for the reproduction setting.
    Image/concat modes have longer prompts, so they use a smaller per-device batch.
    """
    if user_batch_size is not None and user_batch_size > 0:
        return user_batch_size, max(1, 32 // user_batch_size)
    if mode == 'pc':
        return 16, 2
    return 8, 4


def run(
    data_path: str,
    log_path: str,
    mode: str,
    use_text: bool,
    init_checkpoint: str,
    max_steps: int,
    learning_rate: float,
    warmup_steps: int,
    weight_decay: float,
    img_cache_dir: str | None,
    allow_cache_miss_render: bool,
    train_split: str,
    eval_split: str,
    n_points: int,
    img_size: int,
    num_imgs: int,
    batch_size: int | None,
    gradient_accumulation_steps: int | None,
    dataloader_num_workers: int,
    attn_implementation: str,
    save_steps: int,
    eval_steps: int,
    report_to: str | None,
    n_train_samples: int | None,
):
    cad_recode_path = os.path.join(data_path, 'cad-recode-v1.5')
    per_device_bs, default_acc = infer_default_batch(mode, batch_size)
    accumulation_steps = gradient_accumulation_steps or default_acc

    train_dataset = CadRecodeDataset(
        root_dir=cad_recode_path,
        split=train_split,
        n_points=n_points,
        normalize_std_pc=100,
        noise_scale_pc=0.01,
        img_size=img_size,
        normalize_std_img=200,
        noise_scale_img=-1,
        num_imgs=num_imgs,
        mode=mode,
        img_cache_dir=img_cache_dir,
        allow_cache_miss_render=allow_cache_miss_render,
        n_samples=n_train_samples,
    )

    if use_text:
        text_dataset = Text2CADDataset(
            root_dir=os.path.join(data_path, 'text2cad'),
            split='train')
        train_dataset = ConcatDataset([train_dataset, text_dataset])

    eval_dataset = CadRecodeDataset(
        root_dir=cad_recode_path,
        split=eval_split,
        n_points=n_points,
        normalize_std_pc=100,
        noise_scale_pc=None,
        img_size=img_size,
        normalize_std_img=200,
        noise_scale_img=-1,
        num_imgs=num_imgs,
        mode=mode,
        img_cache_dir=img_cache_dir,
        allow_cache_miss_render=allow_cache_miss_render,
    )

    processor = AutoProcessor.from_pretrained(
        'Qwen/Qwen2-VL-2B-Instruct',
        min_pixels=256 * 28 * 28,
        max_pixels=1280 * 28 * 28,
        padding_side='left')

    model = Cadrille.from_pretrained(
        init_checkpoint,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_implementation)

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=log_path,
            logging_dir=log_path,
            per_device_train_batch_size=per_device_bs,
            per_device_eval_batch_size=per_device_bs,
            dataloader_num_workers=dataloader_num_workers,
            max_steps=max_steps,
            lr_scheduler_type='cosine',
            learning_rate=learning_rate,
            warmup_steps=warmup_steps,
            weight_decay=weight_decay,
            gradient_accumulation_steps=accumulation_steps,
            remove_unused_columns=False,
            logging_steps=1000,
            save_total_limit=2,
            save_strategy='steps',
            save_steps=save_steps,
            eval_strategy='steps',
            eval_steps=eval_steps,
            load_best_model_at_end=True,
            report_to=None if report_to in (None, '', 'none') else report_to),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=partial(collate, processor=processor, n_points=n_points),
        tokenizer=processor,
        callbacks=[PrintToFileCallback()])
    trainer.train()


if __name__ == '__main__':
    parser = ArgumentParser(description='Cadrille SFT reproduction trainer for pc/img/pc+img concat experiments.')
    parser.add_argument('--data-path', type=str, default='./data')
    parser.add_argument('--log-path', type=str, default='./work_dirs')
    parser.add_argument('--mode', type=str, default='pc', choices=['pc', 'img', 'pc_img', 'pc_img_concat', 'pc_img_mix3'])
    parser.add_argument('--use-text', action='store_true')
    parser.add_argument('--init-checkpoint', type=str, default='Qwen/Qwen2-VL-2B-Instruct')
    parser.add_argument('--max-steps', type=int, default=120000)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--warmup-steps', type=int, default=1000)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--img-cache-dir', type=str, default=None)
    parser.add_argument('--allow-cache-miss-render', action='store_true')
    parser.add_argument('--train-split', type=str, default='train')
    parser.add_argument('--eval-split', type=str, default='val')
    parser.add_argument('--n-train-samples', type=int, default=None)
    parser.add_argument('--n-points', type=int, default=256)
    parser.add_argument('--img-size', type=int, default=128)
    parser.add_argument('--num-imgs', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--gradient-accumulation-steps', type=int, default=None)
    parser.add_argument('--dataloader-num-workers', type=int, default=18)
    parser.add_argument('--attn-implementation', type=str, default='flash_attention_2')
    parser.add_argument('--save-steps', type=int, default=10000)
    parser.add_argument('--eval-steps', type=int, default=10000)
    parser.add_argument('--report-to', type=str, default='none')
    args = parser.parse_args()
    run(
        data_path=args.data_path,
        log_path=args.log_path,
        mode=args.mode,
        use_text=args.use_text,
        init_checkpoint=args.init_checkpoint,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        img_cache_dir=args.img_cache_dir,
        allow_cache_miss_render=args.allow_cache_miss_render,
        train_split=args.train_split,
        eval_split=args.eval_split,
        n_points=args.n_points,
        img_size=args.img_size,
        num_imgs=args.num_imgs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        dataloader_num_workers=args.dataloader_num_workers,
        attn_implementation=args.attn_implementation,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        report_to=args.report_to,
        n_train_samples=args.n_train_samples,
    )

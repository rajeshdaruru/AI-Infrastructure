# AI-Infrastructure
A working record of my path into ML platform/infra engineering — GPU and distributed training fundamentals, model serving and inference, and the AI infra tooling around them, documented as I build it.

## Core ML Systems

### GPU Training Fundamentals

- Model Training and Use Trained Model: [sentiment-fine-tune-notebook.ipynb](sentiment-fine-tune-notebook.ipynb) ([Kaggle](https://www.kaggle.com/code/rajeshdaruru/1-financial-sentiment-fine-tune-notebook)) — fine-tunes a Hugging Face `transformers` model for financial sentiment classification on the Financial PhraseBank dataset, saves the trained model in portable Hugging Face format, and reloads the saved model to run predictions.
- Train on a Rented GPU: [cifar10-gpu-training/](cifar10-gpu-training/) — rents a cloud GPU, trains ResNet-18 on CIFAR-10 with standard single-GPU speed-ups, and verifies the saved checkpoint reloads correctly.

### Distributed Training: DDP & Sharding

- [ddp-sharding/](ddp-sharding/) — scales training to 2 GPUs with PyTorch DDP, measures scaling efficiency, compares DDP vs FSDP2 (ZeRO-3) memory on Qwen3 models, and connects gradient sync to networking.

## Feast Feature Store

- [feast-feature-store-project/](feast-feature-store-project/) — a small feature store backing a toy fraud model: offline features with point-in-time joins for training, online features (materialized + pushed) for low-latency serving. *(In progress.)*

## License

Code is under the [MIT License](LICENSE). Datasets keep their own licenses, noted in each notebook.


# MMIFEvol

This repository contains the code implementation for the paper "**MMIFEvol: Towards Evolutionary Multimodal Instruction Following**". It provides a framework for the evolution and evaluation of multimodal instructions, focusing on both Task and Constraint dimensions. The codebase includes functionalities for data synthesis, evaluation, and result analysis.

## Installation

We recommend using `mamba` (a faster alternative to `conda`) to manage the environment.


```shell
mamba env create -f environment.yml
mamba activate mmifevol # Activate the environment. Use 'conda activate mmifevol' if using conda.
```
*(Note: Ensure you have `mamba` or `conda` installed. You can install `mamba` via `conda install mamba -n base -c conda-forge`)*

## Data Preparation

This codebase requires the COCO image dataset.

1.  **Download COCO Images**: Please download the COCO dataset (e.g., `train2017` and `val2017`) from the official website [https://cocodataset.org/#download](https://cocodataset.org/#download).
2.  **Download IC9600  from [Google Drive](https://drive.google.com/drive/folders/1N3FSS91e7FkJWUKqT96y_zcsG9CRuIJw?usp=sharing).** into `Model/IC9600/ck.pth`
3.  **Organize Data**: Place the downloaded COCO image files into the `Data/` directory within this repository. A small set of example cases is already provided in this directory for demonstration purposes.
```
    MMIFEvol/
    └── Data/
                ├── coco/
                ├── val2017/
                └── 000000327701.jpg
                └── ...
```

## Quick Start 

To reproduce the key results from the paper, follow these steps:

```bash
mamba activate mmifevol
cd ./Eval
python analysis.py --imageset coco --testmodel qwensmall --evaltype single
```

*   `--imageset`: Specify the image dataset (e.g., `coco`).
*   `--testmodel`: Specify the model to evaluate (e.g., `qwensmall`).
*   `--evaltype`: Specify the evaluation type (e.g., `single` or`multi` ).

## Full Framework

1. Before running code

   - set api key at `./Model/VLLM/gptvl.py` , `./Model/VLLM/seedvl.py` and `./Model/LLM/deepseekapi.py`

2.  Image Selection

   ```shell
   cd ./Evol
   python stage1.py --imageset coco 
   ```

3. Task Evolution

   ```
   python stage2.py --imageset coco --model gpt --nproc 8
   ```

4. Constraint Evolution

   ```
   python stage3.py --imageset coco --model gpt --nproc 8
   ```

5. Ground Truth Generation

   ```
   python gt.py --imageset coco 
   ```

6. Quality Control

   ```
   python qc.py --imagest coco 
   ```

7. Evaluation & Result Analysis

   - ```
     cd ../Eval
     sh eval.sh
     python analysis.py --imageset coco --testmodel qwensmall --evaltype single
     ```

   - If you need to evaluate other models, please implement the loading and inference code of the Model (refer to `./Model/VLLM/qwenvl.py`) and register it in `./Model/models.py`

   

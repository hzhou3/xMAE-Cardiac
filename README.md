# An ECG-informed wearable photoplethysmography foundation model for precise heart rate variability estimation and cardiac rhythm assessment (under review)


![see below](misc/arch.png)

**Overview of the work.**
**a**, Accurate HRV estimation requires precise cardiac timing conventionally derived from ECG; wearable PPG brings passive and scalable monitoring into daily life, but its pulse intervals are altered by variable vascular propagation. 
**b**, xMAE learns ECG-relevant cardiac timing by reconstructing masked ECG from paired 30-s ECG--PPG recordings. Schematic adapted from our prior work~\cite{xmae}.
**c**, Evaluation across independent wearable cohorts, devices and geographical regions.
**d**, After pretraining, the PPG encoder supports PPG-only HRV estimation, cardiac rhythm classification and opportunistic AFib-like episode discovery, as well as age and hypertension phenotyping.

---

### 🛠️ Building from scratch


##### 0. Repo Structure
```
.
├── cfg
│   └── xmae.yaml                # config used during pretraining
├── preprocessing
│   └── process.py               # code to pre-process MCMED dataset
├── utils
│   ├── helper_callbacks.py      # callback helpers during pretraining
│   ├── helper_dataloader.py     # dataloader
│   ├── helper_general.py        # helper functions
│   ├── helper_logger.py         # logger functions
│   ├── helper_models.py         # model loader
│   ├── helper_read_h5.py        # MCMED is preprocessed and saved in h5, this is the same to read it.
│   └── helper_trainer.py        # trainer functions, including optimizer, evaluation per epoch, etc
├── model_arch
│   └── xmae.py                  # full detailed definition of the model
├── Dockerfile                   # Dockerfile that is used for reproduce the dev environment
├── eval_sample_notebook.ipynb   # this is a sample notebook where pretrained model can be loaded and sample data is provided
├── pretrain.py                  # main entry point for pretraining
├── random_sampled_segments.h5   # sample data
├── README.md                    
├── requirements.txt             # python packages used in the notebook
└── xmae_30s.pth.pth             # pretrained weights based on MCMED
```
#### 1. Environment Setup
Our model is built with Python 3.10+ with NVIDIA H200 GPUs; Please follow `Dockerfile` to replicate the enviroment.

#### 2. Downloading Pretraining Data
0. Follow [here](https://physionet.org/content/mc-med/1.0.1/) to download the dataset (MCMED).

1. We provide the script we used for processing the downloaded dataset in `preprocesing\process.py`. This script includes our full signal preprocessing steps. To replicate, sign their data usage agreement, and then download data to local for processing. A few hardcoded path will have to be updated in this python file.


#### 3. Pretraining
`python pretrain.py -c xmae -e experiment-name > output.log`

`-c`: reading cfg from `cfg/xmae.yaml`

`-e`: saving weights to the folder named `experiment-name`

#### 4. Evaluation
0. `eval_sample_notebook.ipynb`: a minimal example to build, load our model and eval it with provided sample data. Please follow `requirements.txt` to install packages.


#### TODOs
- [x] Initial pretraining code release
- [x] Sample evaluation data and script release
- [ ] Plotting scripts

---

## 📖 Cite

This work is built upon our previous project, and if you find this repo or our paper useful, please cite our work.



```
@misc{xmae-long-window,
      title={An ECG-informed wearable photoplethysmography foundation model for precise heart rate variability estimation and cardiac rhythm assessment}, 
      author={Hao Zhou, Sharanya Arcot Desai, etc},
      year={2026}, 
}
```

```
@misc{xmae,
      title={Physiology-Aware Masked Cross-Modal Reconstruction for Biosignal Representation Learning}, 
      author={Hao Zhou and Simon A. Lee and Cyrus Tanade and Keum San Chun and Juhyeon Lee and Migyeong Gwak and Megha Thukral and Justin Sung and Eugene Hwang and Mehrab Bin Morshed and Li Zhu and Viswam Nathan and Md Mahbubur Rahman and Subramaniam Venkatraman and Sharanya Arcot Desai},
      year={2026},
      eprint={2605.00973},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2605.00973}, 
}
```



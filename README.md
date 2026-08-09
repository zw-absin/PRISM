# Multi-Modal Object Re-Identification with Prompt-S6 and Semantic-Aware Knowledge Guidance
Official PyTorch implementation of the paper:

**"Multi-Modal Object Re-Identification with Prompt-S6 and Semantic-Aware Knowledge Guidance"**  
Authors: Weixiang Zhou, Jiabei Zuo, Yuhao Wang, Cong Wang, Huchuan Lu, and Zhixun Su

---

## **Quick Start** 🚀

### Datasets
- **RGBNT201**: [Google Drive](https://drive.google.com/drive/folders/1EscBadX-wMAT56_It5lXY-S3-b5nK1wH)  
- **RGBNT100**: [Baidu Pan](https://pan.baidu.com/s/1xqqh7N4Lctm3RcUdskG0Ug) (Code: `rjin`)  
- **MSVR310**: [Google Drive](https://drive.google.com/file/d/1IxI-fGiluPO_Ies6YjDHeTEuVYhFdYwD/view?usp=drive_link)

### Datasets w/ Mask
- **Three Datasets**: [Datasets](https://pan.baidu.com/s/1vfkZW3LrvRmn0C4UyTDWjA) (Code: `3ksi`)

### Pretrained Models
- **CLIP**: [Baidu Pan](https://pan.baidu.com/s/1YPhaL0YgpI-TQ_pSzXHRKw) (Code: `52fu`)

### Training
```bash
python train_net.py --config_file ./configs/RGBNT201/PRISM.yml
```

### Testing
```bash
python test_net.py --config_file ./configs/RGBNT201/PRISM.yml
```

### Training Example
- **RGBNT201**: [WEIGHT](https://pan.baidu.com/s/1PBv-r9nd3AVialXQirJOwQ)
- **CODE**: 5ywd

### Acknowledgement
Our code is based on [MambaPro](https://github.com/924973292/MambaPro)

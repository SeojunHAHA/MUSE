# MUSE 진행 상황

## 완료된 작업

### 전처리 파이프라인 (MIMIC-IV 2.2)

결과물 위치: `~/Desktop/MIMIC_MUSE/mimic4/`

| 파일 | 크기 |
|------|------|
| hosp_adm_dict_v2.pkl | 3.3GB |
| vocab.pkl | 2.3MB |
| embeddings.txt | 557MB |
| task:mortality/ | train/val/test/no_label txt |
| task:readmission/ | train/val/test/no_label txt |

원본 데이터: `~/Desktop/MIMIC/physionet.org/` (MIMIC-IV 2.2 + MIMIC-IV-Note)

---

### 코드 수정 내역

**src/utils.py**
- `remote_root`, `remote_project_path` 제거
- `raw_data_path = os.path.expanduser("~/Desktop/MIMIC")`
- `processed_data_path = os.path.join(project_path, "processed_data")`
- 실제 processed_data는 `~/Desktop/MIMIC_MUSE`에 있으므로 서버 이전 시 경로 재수정 필요

**src/preprocess/build_vocab_mimic4.py**
- `hosp_adm_dict.pkl` → `hosp_adm_dict_v2.pkl`

**src/preprocess/data_split_mimic4.py**
- `hosp_adm_dict.pkl` → `hosp_adm_dict_v2.pkl`

**src/preprocess/get_code_embeddings.py**
- `device = "mps" if torch.backends.mps.is_available() else "cpu"`
- `num_workers = 0`
- eICU 섹션 주석 처리

**src/preprocess/parse_mimic4_remote.ipynb**
- MIMIC-IV 경로를 2.2로 수정
- 파일명 `.csv` → `.csv.gz` (9개)

---

### 데이터 현황

- 전체 입원: 369,969건
- Medical Codes missing: 0.1%
- Lab Values missing: 22.2%
- Clinical Note missing: 38.6%

---

## 다음 단계: 서버에서 모델 학습

### 1. 환경 세팅

```bash
pip install torch torch_geometric scikit-learn transformers tqdm
```

### 2. helper.py 수정 필요
- `from src.utils import ..., remote_project_path` → `remote_project_path` 제거
- `neptune` / `credentials` 비활성화 또는 제거
- output 경로를 `project_path/output`으로 변경

### 3. processed_data 경로 수정
서버에 데이터 복사 후 `src/utils.py`에서:
```python
processed_data_path = "/서버에서/데이터/경로"
```

### 4. 학습 실행
```bash
PYTHONPATH=/path/to/MUSE python src/core/run.py \
  --dataset mimic4 \
  --task mortality \
  --official_run
```

---

## 실험: batch size effect on GNN inference

**파일**: `src/core/experiment_batch_effect.py`

**가설**: batch_size=1 추론은 cross-patient 정보 교환이 없어 성능 저하.
특히 missing modality 환자에서 차이가 클 것.

**실행**:
```bash
PYTHONPATH=/path/to/MUSE python src/core/experiment_batch_effect.py \
  --checkpoint /path/to/best.ckpt \
  --task mortality \
  --batch_size 512
```

**비교 그룹**:
| 그룹 | 예상 |
|------|------|
| All present (C+L+N) | 차이 작음 |
| Missing lab (C+N) | 차이 있음 |
| Missing note (C+L) | 차이 있음 |
| Missing lab+note (C only) | 차이 가장 큼 |

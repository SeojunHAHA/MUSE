import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing


# ──────────────────────────────────────────────────────────────────────────────
# EdgeSAGEConv : 단일 GNN 레이어 (= 1 hop)
#
# GraphSAGE를 엣지 attr까지 포함하도록 확장한 MessagePassing 레이어.
# PyG propagate() 호출 시 message → aggregate → update 순서로 실행됨.
#
#   message()  : 송신 노드(x_j) + 엣지 attr를 concat → Linear+ReLU → 메시지 벡터
#   aggregate(): 수신 노드 기준으로 인접 메시지들을 mean pooling (aggr="mean")
#   update()   : concat(aggregated 결과, 수신 노드 자신 x) → Linear+ReLU → 새 임베딩
#
# aggr="mean"이므로 modality 노드는 연결된 모든 환자 메시지를 평균냄
# → 2hop부터 shared modality 노드를 통해 다른 환자 정보가 patient 임베딩에 유입됨
# ──────────────────────────────────────────────────────────────────────────────
class EdgeSAGEConv(MessagePassing):
    def __init__(self, in_channels, out_channels, edge_channels, normalize_emb, aggr="mean", **kwargs):
        super(EdgeSAGEConv, self).__init__(aggr=aggr, **kwargs)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.edge_channels = edge_channels
        self.normalize_emb = normalize_emb

        self.message_lin = nn.Linear(in_channels + edge_channels, out_channels)
        self.agg_lin = nn.Linear(in_channels + out_channels, out_channels)
        self.message_activation = nn.ReLU()
        self.update_activation = nn.ReLU()

    # propagate()가 내부적으로 message → aggregate → update를 차례로 호출
    def forward(self, x, edge_attr, edge_index):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    # [step 1] 각 엣지마다: concat(송신 노드 x_j, 엣지 attr) → Linear+ReLU → 메시지
    def message(self, x_i, x_j, edge_attr, edge_index):
        m_j = torch.cat((x_j, edge_attr), dim=-1)
        m_j = self.message_activation(self.message_lin(m_j))
        return m_j

    # [step 2→3] mean(메시지들) 후, concat(aggregated, 자신 x) → Linear+ReLU → 새 노드 임베딩
    # aggr_out: 이웃으로부터 mean pooling된 결과 (2hop부터는 다른 환자 정보가 섞인 상태)
    def update(self, aggr_out, x):
        aggr_out = self.update_activation(self.agg_lin(torch.cat((aggr_out, x), dim=-1)))
        if self.normalize_emb:
            aggr_out = F.normalize(aggr_out, p=2, dim=-1)
        return aggr_out

    def __repr__(self):
        return '{}({}, {}, edge_channels={})'.format(self.__class__.__name__, self.in_channels, self.out_channels,
                                                     self.edge_channels)


# ──────────────────────────────────────────────────────────────────────────────
# GNNStack : EdgeSAGEConv를 num_layers번 쌓은 다중 hop GNN
#
# 매 hop마다:
#   1. EdgeSAGEConv로 모든 노드 임베딩 업데이트
#   2. (마지막 hop 제외) 업데이트된 노드 임베딩으로 엣지 attr도 갱신
#      → 갱신된 엣지 attr이 다음 hop의 message() 입력으로 들어감
#
# 입력: 그래프 전체 (환자 노드 + modality 노드), 엣지 attr, 엣지 인덱스
# 출력: num_layers hop 후의 노드 임베딩 전체
# ──────────────────────────────────────────────────────────────────────────────
class GNNStack(torch.nn.Module):
    def __init__(self, node_channels, edge_channels, normalize_embs, num_layers, dropout):
        super(GNNStack, self).__init__()
        self.node_channels = node_channels
        self.edge_channels = edge_channels
        self.normalize_embs = normalize_embs
        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = self.build_convs(node_channels, edge_channels, normalize_embs, num_layers)
        self.edge_update_mlps = self.build_edge_update_mlps(node_channels, edge_channels, num_layers)

    # num_layers개의 EdgeSAGEConv 레이어 생성 (각 hop마다 독립된 파라미터)
    def build_convs(self, node_channels, edge_channels, normalize_embs, num_layers):
        convs = nn.ModuleList()
        for l in range(num_layers):
            conv = EdgeSAGEConv(node_channels, node_channels, edge_channels, normalize_embs[l])
            convs.append(conv)
        return convs

    # hop 사이 엣지 attr 갱신용 MLP (num_layers-1개, 마지막 hop 후에는 사용 안 함)
    def build_edge_update_mlps(self, node_channels, edge_channels, num_layers):
        edge_update_mlps = nn.ModuleList()
        for l in range(num_layers - 1):
            edge_update_mlp = nn.Sequential(
                nn.Linear(node_channels + node_channels + edge_channels, edge_channels),
                nn.ReLU()
            )
            edge_update_mlps.append(edge_update_mlp)
        return edge_update_mlps

    # 엣지 attr 갱신: concat(엣지 양 끝 노드 임베딩, 현재 엣지 attr) → MLP → 새 엣지 attr
    def update_edge_attr(self, x, edge_attr, edge_index, mlp):
        x_i = x[edge_index[0], :]
        x_j = x[edge_index[1], :]
        edge_attr = mlp(torch.cat((x_i, x_j, edge_attr), dim=-1))
        return edge_attr

    # num_layers번 반복 = num_layers hop
    # 루프 1회 = 1 hop (모든 노드가 직접 연결된 이웃으로부터 정보를 한 번 수집)
    def forward(self, x, edge_attr, edge_index):
        for l, conv in enumerate(self.convs):
            # l번째 hop: 이웃 노드로부터 메시지 집계 후 전체 노드 임베딩 업데이트
            x = conv(x, edge_attr, edge_index)
            if l < self.num_layers - 1:
                # 마지막 hop이 아니면: dropout 후 엣지 attr도 갱신 (다음 hop 입력에 사용)
                x = F.dropout(x, p=self.dropout, training=self.training)
                edge_attr = self.update_edge_attr(x, edge_attr, edge_index, self.edge_update_mlps[l])
        return x


# ──────────────────────────────────────────────────────────────────────────────
# MML : MUSE의 최상위 GNN 모듈
#
# 역할:
#   - 배치 내 환자 + shared modality 노드로 이분 그래프(bipartite graph)를 구성
#   - GNNStack으로 그래프를 처리해 환자 임베딩 추출
#   - 학습 시: edgedrop augmentation으로 augmented 그래프도 생성
#              unsupervised CL loss + supervised CL loss + classification loss 반환
#   - 추론 시: loss 없이 예측 확률/logit만 반환
#
# 그래프 구조:
#   노드: [patient_0, ..., patient_{B-1}, modality_0, modality_1, modality_2]
#         환자 노드 초기값 = ones(B, hidden_dim)
#         modality 노드 = nn.Parameter(randn(3, hidden_dim)) — 학습 가능
#   엣지: flag=1인 (환자, modality) 쌍만 연결 (양방향)
#   엣지 attr: 해당 환자의 modality 인코더 출력 임베딩
#
# 핵심:
#   - 배치 전체가 하나의 이분 그래프로 들어감
#   - 2hop부터 shared modality 노드를 통해 다른 환자 정보가 유입됨
#   - 따라서 추론 시에도 배치 구성에 따라 결과가 달라질 수 있음
# ──────────────────────────────────────────────────────────────────────────────
class MML(nn.Module):
    def __init__(self, num_modalities, hidden_channels, normalize_embs, num_layers, dropout, num_classes):
        super(MML, self).__init__()
        self.num_classes = num_classes
        # 배치 전체가 공유하는 modality 노드 — 학습 가능한 파라미터 (randn으로 초기화)
        # 논문의 one-hot 3차원 초기화와 달리, 코드에서는 128차원 학습 가능 벡터로 구현됨
        self.modality_nodes = nn.Parameter(torch.randn(num_modalities, hidden_channels))
        if normalize_embs is None:
            normalize_embs = [False] * num_layers
        else:
            normalize_embs = [bool(int(i)) for i in normalize_embs]
        self.gnn = GNNStack(hidden_channels, hidden_channels, normalize_embs, num_layers, dropout)
        # temperature 파라미터 (고정값, 학습 안 함)
        self.tau = nn.Parameter(torch.tensor(1 / 0.07), requires_grad=False)

        # contrastive learning용 projection head
        self.cl_projection = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.Tanh(),
        )

        # 최종 분류기
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, num_classes),
        )
        if num_classes == 1:
            self.act = nn.Sigmoid()
        else:
            self.act = nn.Softmax(dim=-1)

    # data augmentation: 환자별로 50% 확률로, 가진 modality 중 일부를 랜덤하게 제거
    # modality가 1개뿐인 환자는 건드리지 않음 (최소 1개 유지)
    def edgedrop(self, flag):
        n, m = flag.size()
        for i in range(n):
            count_ones = flag[i].sum().item()

            if torch.rand(1) < 0.5:
                continue

            if count_ones <= 1:
                continue

            # Randomly choose how many 1s we want to keep
            keep_count = torch.randint(1, count_ones, (1,)).item()

            # Get the indices of 1s in the row
            one_indices = (flag[i] == 1).nonzero(as_tuple=True)[0]

            # Randomly shuffle the indices
            one_indices = one_indices[torch.randperm(one_indices.size(0))]

            # Set the 1s we don't want to keep to 0
            mask_count = count_ones - keep_count
            flag[i][one_indices[:mask_count]] = 0

        return flag

    # unsupervised contrastive loss: 원본 그래프 임베딩 u vs augmented 그래프 임베딩 au
    # 같은 환자(대각 원소)끼리 유사하도록, InfoNCE(cross-entropy) 형태
    def unsup_ce_loss(self, zaz_s):
        target = torch.arange(zaz_s.size(0), device=zaz_s.device)
        loss = F.cross_entropy(zaz_s, target)
        loss_t = F.cross_entropy(zaz_s.t(), target)
        return (loss + loss_t) / 2

    # supervised contrastive loss: 레이블이 있는 환자들끼리 같은 클래스면 유사하게, 다른 클래스면 멀어지도록
    def sup_ce_loss(self, z_s, zaz_s, y):
        y = y.view(-1, 1)
        target = (y == y.t()).float()
        loss_z = F.binary_cross_entropy_with_logits(z_s, target)
        loss_zaz = F.binary_cross_entropy_with_logits(zaz_s, target)
        loss_zaz_t = F.binary_cross_entropy_with_logits(zaz_s.t(), target)
        return (2 * loss_z + loss_zaz + loss_zaz_t) / 4

    # classification loss: 레이블 있는 환자에 대해서만 계산
    def classification_loss(self, l, y):
        if self.num_classes == 1:
            loss = F.binary_cross_entropy_with_logits(l.squeeze(-1), y)
        else:
            loss = F.cross_entropy(l, y)
        return loss

    # 학습용 forward: 원본 + augmented 두 그래프를 각각 GNN에 통과시켜 세 가지 loss 합산 반환
    def forward(self,
                x1, x1_flag,
                x2, x2_flag,
                x3, x3_flag,
                y, y_flag):
        batch_size = x1.size(0)
        hidden_dim = x1.size(1)

        # ── 원본 그래프 구성 ──
        x_flag = torch.stack([x1_flag, x2_flag, x3_flag], dim=1)   # [B, 3] 모달리티 존재 여부
        x = torch.stack([x1, x2, x3], dim=1)                        # [B, 3, hidden_dim]

        g_patient_nodes = torch.ones(batch_size, hidden_dim)         # 환자 노드 초기값 (all-ones)
        g_patient_nodes = g_patient_nodes.to(x1.device)
        g_nodes = torch.cat([g_patient_nodes, self.modality_nodes], dim=0)  # [B+3, hidden_dim]
        g_edge_index = x_flag.nonzero().t()                          # flag=1인 (환자idx, modality컬럼) 쌍
        g_edge_index[1] += batch_size                                # modality 노드 인덱스를 B 이후로 offset
        g_edge_index = torch.cat([g_edge_index, g_edge_index.flip([0])], dim=1)  # 양방향 엣지
        g_edge_attr = x[x_flag].repeat(2, 1)                        # 엣지 attr = 모달리티 임베딩 (양방향 repeat)
        z = self.gnn(g_nodes, g_edge_attr, g_edge_index)             # GNN 통과

        # ── augmented 그래프 구성 (edgedrop 적용) ──
        ag_x_flag = x_flag.clone()
        ag_x_flag = self.edgedrop(ag_x_flag)                         # 일부 modality 엣지 랜덤 제거
        ag_patient_nodes = torch.ones(batch_size, hidden_dim)
        ag_patient_nodes = ag_patient_nodes.to(x1.device)
        ag_nodes = torch.cat([ag_patient_nodes, self.modality_nodes], dim=0)
        ag_edge_index = ag_x_flag.nonzero().t()
        ag_edge_index[1] += batch_size
        ag_edge_index = torch.cat([ag_edge_index, ag_edge_index.flip([0])], dim=1)
        ag_edge_attr = x[ag_x_flag].repeat(2, 1)
        az = self.gnn(ag_nodes, ag_edge_attr, ag_edge_index)

        # modality 노드 제외, 환자 노드 임베딩만 추출
        z = z[:batch_size]
        az = az[:batch_size]

        # ── contrastive learning loss ──
        u = self.cl_projection(z)
        u = F.normalize(u, dim=-1)
        au = self.cl_projection(az)
        au = F.normalize(au, dim=-1)
        uau_s = torch.matmul(u, au.t()) * self.tau                   # 유사도 행렬 (원본 vs augmented)
        unsup_loss = self.unsup_ce_loss(uau_s)                       # 레이블 무관 CL loss

        u = u[y_flag]
        au = au[y_flag]
        y = y[y_flag]
        u_s = torch.matmul(u, u.t()) * self.tau                      # 레이블 있는 환자끼리 유사도
        uau_s = torch.matmul(u, au.t()) * self.tau
        sup_loss = self.sup_ce_loss(u_s, uau_s, y)                   # 레이블 기반 CL loss

        # ── classification loss (레이블 있는 환자만) ──
        z = z[y_flag]
        logits = self.classifier(z)
        cls_loss = self.classification_loss(logits, y)

        return 0.5 * unsup_loss + 0.5 * sup_loss + cls_loss

    # 추론용 forward: augmentation/loss 없이 예측 확률과 logit만 반환
    # 배치 전체가 하나의 이분 그래프로 들어가므로, 2hop부터 다른 환자 정보가 유입됨
    def inference(self,
                  x1, x1_flag,
                  x2, x2_flag,
                  x3, x3_flag):
        batch_size = x1.size(0)
        hidden_dim = x1.size(1)

        # [batch_size, 3] 각 환자별 모달리티 존재 여부
        x_flag = torch.stack([x1_flag, x2_flag, x3_flag], dim=1)
        # [batch_size, 3, hidden_dim] 모달리티 임베딩
        x = torch.stack([x1, x2, x3], dim=1)

        # 환자 노드 초기값: all-ones 벡터 (학습 가능한 파라미터 아님)
        g_patient_nodes = torch.ones(batch_size, hidden_dim)
        g_patient_nodes = g_patient_nodes.to(x1.device)
        # [batch_size+3, hidden_dim] 배치 내 전체 환자 + 3개 shared modality 노드를 하나의 그래프로
        g_nodes = torch.cat([g_patient_nodes, self.modality_nodes], dim=0)
        # flag=1인 (환자, 모달리티) 쌍만 엣지 생성
        g_edge_index = x_flag.nonzero().t()
        # modality 노드 인덱스를 환자 노드 뒤로 offset (노드 목록에서 환자 뒤에 붙어있으므로)
        g_edge_index[1] += batch_size
        # 양방향 엣지: 환자→modality, modality→환자 모두 생성
        g_edge_index = torch.cat([g_edge_index, g_edge_index.flip([0])], dim=1)
        # 엣지 attr = 해당 모달리티 인코더 출력 (양방향이므로 repeat으로 2배)
        g_edge_attr = x[x_flag].repeat(2, 1)

        # GNN으로 배치 내 전체 환자-모달리티 이분 그래프 처리 (num_layers hop)
        z = self.gnn(g_nodes, g_edge_attr, g_edge_index)
        # modality 노드 제외, 환자 노드 임베딩만 추출
        z = z[:batch_size]

        logits = self.classifier(z)
        if self.num_classes == 1:
            logits = logits.squeeze(-1)
        y_scores = self.act(logits)
        return y_scores, logits

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
import time
import numpy as np
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
from torch_geometric.utils import negative_sampling
from dataset.original_dataset import original_dataset
from utils.dataset_utils import *
from utils import utils


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, reduction='mean', task_type='classification'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        self.task_type = task_type  # 'classification' or 'regression'

    def forward(self, input, target):
        if self.task_type == 'classification':
            ce_loss = F.cross_entropy(input, target, reduction='none')
            pt = torch.exp(-ce_loss)
            focal_loss = (1 - pt) ** self.gamma * ce_loss
            if self.alpha is not None:
                alpha_t = self.alpha[target]
                focal_loss = alpha_t * focal_loss
        else:
            bce_loss = F.binary_cross_entropy_with_logits(input, target, reduction='none')
            pt = torch.exp(-bce_loss)
            focal_loss = (1 - pt) ** self.gamma * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class Aggregator:
    def __init__(self, run, target_model, data, shard_data, args, logger, affected_shard=None):
        self.logger = logger
        self.args = args
        self.data_store = original_dataset(self.args, logger)

        self.run = run
        self.target_model = target_model
        self.data = data
        self.shard_data = shard_data
        self.affected_shard = affected_shard
        self.num_shards = args['num_shards']

        self.unified_dim = self.args.get('unified_dim', 128)
        self.attention_hidden_dim = self.args.get('attention_hidden_dim', 64)
        self.agg_epochs = self.args.get('agg_epochs', 50)
        self.agg_lr = self.args.get('agg_lr', 5e-3)
        self.focal_gamma = self.args.get('focal_gamma', 2.0)
        self.focal_alpha = self.args.get('focal_alpha', None)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger.info(f"Attention Aggregator initialized on device: {self.device}")

    def _load_shard_model(self, shard):
        if self.affected_shard is not None and shard in self.affected_shard:
            load_target_model(self.logger, self.args, self.run, self.target_model, shard, "_unlearned")
        else:
            load_target_model(self.logger, self.args, self.run, self.target_model, shard, "")

    def _remaining_train_indices(self):
        data = self.data
        if hasattr(data, 'train_mask') and data.train_mask is not None:
            train_mask = data.train_mask.detach().cpu().bool().numpy()
            if hasattr(data, 'test_mask') and data.test_mask is not None:
                test_mask = data.test_mask.detach().cpu().bool().numpy()
                remain = np.logical_and(train_mask, np.logical_not(test_mask))
                if remain.sum() == 0:
                    remain = train_mask
            else:
                remain = train_mask
            return np.sort(np.where(remain)[0])
        if hasattr(data, 'train_indices'):
            return np.sort(np.asarray(data.train_indices))
        raise ValueError("Cannot determine remaining training nodes for aggregator fitting.")

    def _build_train_eval_graph(self):
        train_indices = self._remaining_train_indices()
        x = self.data.x[train_indices]
        y = self.data.y[train_indices]
        edge_index = utils.filter_edge_index(self.data.edge_index, train_indices, reindex=True)
        if not isinstance(edge_index, torch.Tensor):
            edge_index = torch.from_numpy(np.asarray(edge_index)).long()
        train_eval = Data(x=x, edge_index=edge_index, y=y)
        n = train_eval.num_nodes
        train_eval.train_mask = torch.zeros(n, dtype=torch.bool)
        train_eval.test_mask = torch.ones(n, dtype=torch.bool)
        return train_eval, train_indices

    def _edge_pair_features(self, node_feat, pos_edge_index, neg_edge_index):
        pos_edge_index = pos_edge_index.to(node_feat.device)
        neg_edge_index = neg_edge_index.to(node_feat.device)
        edges = torch.cat([pos_edge_index, neg_edge_index], dim=1)
        return torch.cat([node_feat[edges[0]], node_feat[edges[1]]], dim=1).detach()

    def _collect_graph_outputs(self, graphs):
        loader = DataLoader(graphs, batch_size=64, shuffle=False)
        posteriors, feats, labels = [], [], []
        for tmpdata in loader:
            tmpdata = tmpdata.to(self.device)
            logits = self.target_model.model(tmpdata.x, tmpdata.edge_index, batch=tmpdata.batch)
            posteriors.append(logits.detach())
            graph_feat = torch.zeros((logits.shape[0], tmpdata.x.shape[1]), device=tmpdata.x.device)
            for i in range(logits.shape[0]):
                graph_feat[i] = tmpdata.x[tmpdata.batch == i].mean(dim=0)
            feats.append(graph_feat.detach())
            labels.append(tmpdata.y.detach().cpu().numpy())
        return torch.cat(posteriors), torch.cat(feats), np.concatenate(labels)

    def generate_posterior(self, suffix=""):
        if self.args["downstream_task"] == "node":
            train_eval, _ = self._build_train_eval_graph()
            self.train_label = train_eval.y.detach().cpu().numpy()
            self.test_label = self.shard_data[0].y[self.shard_data[0]['test_mask']].detach().cpu().numpy()
            self.train_embeddings = train_eval.x.detach()
            self.test_embeddings = self.shard_data[0].x[self.shard_data[0]['test_mask']].detach()
            self.train_posteriors = {}
            self.test_posteriors = {}

            for shard in range(self.args['num_shards']):
                self._load_shard_model(shard)

                self.target_model.data = train_eval
                self.train_posteriors[shard] = self.target_model.posterior(train_eval.test_mask)

                self.target_model.data = self.shard_data[shard]
                self.test_posteriors[shard] = self.target_model.posterior()

            self.posteriors = self.test_posteriors
            self.true_label = self.test_label
            self.logger.info(
                f"Saving test posteriors. Aggregator will fit on {len(self.train_label)} train nodes and evaluate on {len(self.test_label)} test nodes."
            )
            save_posteriors(self.logger, self.args, self.posteriors, self.run, suffix)

        elif self.args["downstream_task"] == "edge":
            train_pos = self.data.train_edge_index
            test_pos = self.shard_data[0].test_edge_index
            num_nodes = self.data.num_nodes
            train_neg = negative_sampling(
                edge_index=train_pos, num_nodes=num_nodes, num_neg_samples=train_pos.size(1)
            )
            test_neg = negative_sampling(
                edge_index=test_pos, num_nodes=self.shard_data[0].num_nodes, num_neg_samples=test_pos.size(1)
            )

            self.train_label = torch.cat([
                torch.ones(train_pos.size(1), dtype=torch.float32),
                torch.zeros(train_neg.size(1), dtype=torch.float32)
            ]).numpy()
            self.test_label = torch.cat([
                torch.ones(test_pos.size(1), dtype=torch.float32),
                torch.zeros(test_neg.size(1), dtype=torch.float32)
            ]).numpy()
            self.train_embeddings = self._edge_pair_features(self.data.x, train_pos, train_neg)
            self.test_embeddings = self._edge_pair_features(self.shard_data[0].x, test_pos, test_neg)
            self.train_posteriors = {}
            self.test_posteriors = {}

            for shard in range(self.args['num_shards']):
                self._load_shard_model(shard)
                self.target_model.data = self.shard_data[shard]
                self.train_posteriors[shard] = self.target_model.posterior_edge(train_pos, train_neg)
                self.test_posteriors[shard] = self.target_model.posterior_edge(test_pos, test_neg)

            self.posteriors = self.test_posteriors
            self.true_label = self.test_label
            self.logger.info(
                f"Saving test posteriors. Aggregator will fit on {len(self.train_label)} train edges and evaluate on {len(self.test_label)} test edges."
            )
            save_posteriors(self.logger, self.args, self.posteriors, self.run, suffix)

        else:
            train_graphs = self.data[0]
            self.train_posteriors = []
            self.test_posteriors = []
            self.train_embeddings = None
            self.test_embeddings = None
            self.train_label = None
            self.test_label = None

            for shard in range(self.args['num_shards']):
                self._load_shard_model(shard)
                train_post, train_feat, train_y = self._collect_graph_outputs(train_graphs)
                test_post, test_feat, test_y = self._collect_graph_outputs(self.shard_data[shard][1])
                self.train_posteriors.append(train_post)
                self.test_posteriors.append(test_post)
                if shard == 0:
                    self.train_embeddings = train_feat
                    self.test_embeddings = test_feat
                    self.train_label = train_y
                    self.test_label = test_y

            self.train_posteriors = torch.stack(self.train_posteriors, dim=0)
            self.test_posteriors = torch.stack(self.test_posteriors, dim=0)
            self.posteriors = self.test_posteriors
            self.true_label = self.test_label
            save_posteriors(self.logger, self.args, self.posteriors, self.run, suffix)

    def aggregate(self, data):
        aggregate_metric, t = self._attention_based_aggregator()
        return aggregate_metric

    def _as_h_list(self, posteriors):
        if isinstance(posteriors, dict):
            h_list = [posteriors[shard].to(self.device) for shard in range(self.num_shards)]
        else:
            h_list = [h.to(self.device) for h in posteriors]
        return [h.unsqueeze(1) if h.dim() == 1 else h for h in h_list]

    def _as_label_tensor(self, labels, task_type):
        if isinstance(labels, torch.Tensor):
            y = labels.to(self.device)
        else:
            y = torch.tensor(labels, device=self.device)
        return y.float() if task_type == 'regression' else y.long()

    def _aggregator_forward(self, h_list, x, transformation_layers, attention_net, classifier):
        h_prime_list = [transformation_layers[shard](h_list[shard]) for shard in range(self.num_shards)]
        c_list = [torch.cat([h_prime, x], dim=1) for h_prime in h_prime_list]
        attention_scores = torch.stack([attention_net(c) for c in c_list], dim=1)
        attention_weights = F.softmax(attention_scores, dim=1)
        h_prime_stack = torch.stack(h_prime_list, dim=1)
        h_agg = (attention_weights * h_prime_stack).sum(dim=1)
        logits = classifier(h_agg)
        if self.args["downstream_task"] == "edge":
            logits = logits.squeeze(1)
        return logits, attention_weights

    def _attention_based_aggregator(self):
        start_time = time.time()

        train_h_list = self._as_h_list(self.train_posteriors)
        test_h_list = self._as_h_list(self.test_posteriors)
        x_train = self.train_embeddings.to(self.device)
        x_test = self.test_embeddings.to(self.device)

        out_dim = train_h_list[0].shape[1]
        feat_dim = x_train.shape[1]
        num_classes = out_dim if self.args["downstream_task"] != "edge" else 1

        if self.args["downstream_task"] == "edge":
            task_type = 'regression'
        else:
            task_type = 'classification'
        y_train = self._as_label_tensor(self.train_label, task_type)

        transformation_layers = nn.ModuleList([
            nn.Linear(out_dim, self.unified_dim, bias=True) for _ in range(self.num_shards)
        ]).to(self.device)

        attention_net = nn.Sequential(
            nn.Linear(self.unified_dim + feat_dim, self.attention_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.attention_hidden_dim, 1)
        ).to(self.device)

        classifier = nn.Linear(self.unified_dim, num_classes).to(self.device)

        focal_loss = FocalLoss(
            gamma=self.focal_gamma,
            alpha=self.focal_alpha,
            task_type=task_type
        )

        optimizer = torch.optim.AdamW(
            list(transformation_layers.parameters()) +
            list(attention_net.parameters()) +
            list(classifier.parameters()),
            lr=self.agg_lr,
            weight_decay=1e-5
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.agg_epochs)

        transformation_layers.train()
        attention_net.train()
        classifier.train()

        for epoch in range(self.agg_epochs):
            optimizer.zero_grad()
            logits, _ = self._aggregator_forward(
                train_h_list, x_train, transformation_layers, attention_net, classifier
            )
            loss = focal_loss(logits, y_train)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(transformation_layers.parameters()) +
                list(attention_net.parameters()) +
                list(classifier.parameters()),
                max_norm=1.0
            )
            optimizer.step()
            scheduler.step()

            if (epoch + 1) % 10 == 0:
                self.logger.info(
                    f"Attention Aggregation Epoch [{epoch+1}/{self.agg_epochs}], Train Loss: {loss.item():.4f}"
                )

        transformation_layers.eval()
        attention_net.eval()
        classifier.eval()

        with torch.no_grad():
            logits, attention_weights = self._aggregator_forward(
                test_h_list, x_test, transformation_layers, attention_net, classifier
            )

            if self.args["downstream_task"] == "node":
                pred = logits.argmax(dim=1).cpu().numpy()
                metric = f1_score(self.test_label, pred, average="micro")
            elif self.args["downstream_task"] == "edge":
                pred_proba = torch.sigmoid(logits).cpu().numpy()
                metric = roc_auc_score(self.test_label, pred_proba, average="micro")
            elif self.args["downstream_task"] == "graph":
                pred = logits.argmax(dim=1).cpu().numpy()
                metric = accuracy_score(self.test_label, pred)

        aggr_time = time.time() - start_time
        self.logger.info(f"Attention-based Aggregation Results - Metric: {metric:.4f}, Time: {aggr_time:.2f}s")
        self.logger.info(
            f"Attention Weights Stats - Mean: {attention_weights.mean().item():.4f}, Std: {attention_weights.std().item():.4f}"
        )

        return metric, aggr_time

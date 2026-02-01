import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
import time
import numpy as np
from torch_geometric.loader import DataLoader
from dataset.original_dataset import original_dataset
from utils.dataset_utils import *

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

    def generate_posterior(self, suffix=""):
        if self.args["downstream_task"] == "node":
            self.true_label = self.shard_data[0].y[self.shard_data[0]['test_mask']].detach().cpu().numpy()
            self.posteriors = {}
            self.test_embeddings = []  
            for shard in range(self.args['num_shards']):
                self.target_model.data = self.shard_data[shard]
                if self.affected_shard is not None and shard in self.affected_shard:
                    load_target_model(self.logger, self.args, self.run, self.target_model, shard, "_unlearned")
                else:
                    load_target_model(self.logger, self.args, self.run, self.target_model, shard, "")

                posterior = self.target_model.posterior()
                self.posteriors[shard] = posterior
                if shard == 0:
                    self.test_embeddings = self.shard_data[shard].x[self.shard_data[shard]['test_mask']].detach()
            
            self.logger.info("Saving posteriors and node features.")
            save_posteriors(self.logger, self.args, self.posteriors, self.run, suffix)
                    
        elif self.args["downstream_task"] == "edge":
            pos_edge_labels = torch.ones(self.shard_data[0].test_edge_index.size(1), dtype=torch.float32)
            neg_edge_labels = torch.zeros(self.shard_data[0].test_edge_index.size(1), dtype=torch.float32)

            self.true_label = torch.cat((pos_edge_labels, neg_edge_labels)).detach().cpu().numpy()
            self.posteriors = {}
            self.test_embeddings = []  
            for shard in range(self.args['num_shards']):
                self.target_model.data = self.shard_data[shard]
                if self.affected_shard is not None and shard in self.affected_shard:
                    load_target_model(self.logger, self.args, self.run, self.target_model, shard, "_unlearned")
                else:
                    load_target_model(self.logger, self.args, self.run, self.target_model, shard, "")

                posterior = self.target_model.posterior_edge()
                self.posteriors[shard] = posterior

                if shard == 0:
                    edge_idx = self.shard_data[shard].test_edge_index
                    node_feat = self.shard_data[shard].x
                    edge_feat = torch.cat([node_feat[edge_idx[0]], node_feat[edge_idx[1]]], dim=1)
                    self.test_embeddings = edge_feat.detach()
            
            self.logger.info("Saving posteriors and edge features.")
            save_posteriors(self.logger, self.args, self.posteriors, self.run, suffix)
        else:
            self.posteriors = []
            self.true_label = []
            self.test_embeddings = []
            test_loader = DataLoader(self.shard_data[0][1], batch_size=64, shuffle=False)
            for tmpdata in test_loader:
                self.true_label.append(tmpdata.y.detach().cpu().numpy())
            for shard in range(self.args['num_shards']):
                graph_data = self.shard_data[shard]
                if self.affected_shard is not None and shard in self.affected_shard:
                    load_target_model(self.logger, self.args, self.run, self.target_model, shard, "_unlearned")
                else:
                    load_target_model(self.logger, self.args, self.run, self.target_model, shard, "")
                test_loader = DataLoader(graph_data[1], batch_size=64, shuffle=False)
                tmp_posteriors = []
                tmp_feats = []
                for tmpdata in test_loader:
                    tmpdata = tmpdata.cuda()
                    logits = self.target_model.model(tmpdata.x, tmpdata.edge_index, batch=tmpdata.batch)
                    tmp_posteriors.append(logits)
                    graph_feat = torch.zeros((logits.shape[0], tmpdata.x.shape[1]), device=tmpdata.x.device)
                    for i in range(logits.shape[0]):
                        graph_feat[i] = tmpdata.x[tmpdata.batch == i].mean(dim=0)
                    tmp_feats.append(graph_feat)
                self.posteriors.append(torch.cat(tmp_posteriors))
                if shard == 0:
                    self.test_embeddings = torch.cat(tmp_feats).detach()
            self.posteriors = torch.stack(self.posteriors, dim=0)
            self.true_label = np.concatenate(self.true_label)
            save_posteriors(self.logger, self.args, self.posteriors, self.run, suffix)
                
    def aggregate(self, data):
        aggregate_metric, t = self._attention_based_aggregator()
        return aggregate_metric

    def _attention_based_aggregator(self):
        start_time = time.time()

        h_list = []
        if isinstance(self.posteriors, dict):
            for shard in range(self.num_shards):
                h = self.posteriors[shard].to(self.device)
                h_list.append(h)
        else:
            h_list = [h.to(self.device) for h in self.posteriors]
        
        x = self.test_embeddings.to(self.device)
        if isinstance(self.true_label, torch.Tensor):
            y_true = self.true_label.to(self.device)
        else:
            y_true = torch.tensor(self.true_label, device=self.device)
        
        num_samples = h_list[0].shape[0]
        out_dim = h_list[0].shape[1]  
        feat_dim = x.shape[1]  
        num_classes = out_dim if self.args["downstream_task"] != "edge" else 1  

        if self.args["downstream_task"] == "edge":
            y_true = y_true.float()
            task_type = 'regression'
        else:
            y_true = y_true.long()
            task_type = 'classification'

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

            h_prime_list = []
            for shard in range(self.num_shards):
                h_prime = transformation_layers[shard](h_list[shard])
                h_prime_list.append(h_prime)

            c_list = []
            for h_prime in h_prime_list:
                c = torch.cat([h_prime, x], dim=1)
                c_list.append(c)

            attention_scores = torch.stack([attention_net(c) for c in c_list], dim=1)
            attention_weights = F.softmax(attention_scores, dim=1)

            h_prime_stack = torch.stack(h_prime_list, dim=1)  
            h_agg = (attention_weights * h_prime_stack).sum(dim=1)

            logits = classifier(h_agg)  
            if self.args["downstream_task"] == "edge":
                logits = logits.squeeze(1) 

            loss = focal_loss(logits, y_true)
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
                self.logger.info(f"Attention Aggregation Epoch [{epoch+1}/{self.agg_epochs}], Loss: {loss.item():.4f}")

        transformation_layers.eval()
        attention_net.eval()
        classifier.eval()
        
        with torch.no_grad():
            h_prime_list = [transformation_layers[shard](h_list[shard]) for shard in range(self.num_shards)]
            c_list = [torch.cat([h_prime, x], dim=1) for h_prime in h_prime_list]
            attention_scores = torch.stack([attention_net(c) for c in c_list], dim=1)
            attention_weights = F.softmax(attention_scores, dim=1)
            h_prime_stack = torch.stack(h_prime_list, dim=1)
            h_agg = (attention_weights * h_prime_stack).sum(dim=1)
            logits = classifier(h_agg)
            if self.args["downstream_task"] == "edge":
                logits = logits.squeeze(1)

            if self.args["downstream_task"] == "node":
                pred = logits.argmax(dim=1).cpu().numpy()
                metric = f1_score(self.true_label, pred, average="micro")
            elif self.args["downstream_task"] == "edge":
                pred_proba = torch.sigmoid(logits).cpu().numpy()
                metric = roc_auc_score(self.true_label, pred_proba, average="micro")
            elif self.args["downstream_task"] == "graph":
                pred = logits.argmax(dim=1).cpu().numpy()
                metric = accuracy_score(self.true_label, pred)

        aggr_time = time.time() - start_time
        self.logger.info(f"Attention-based Aggregation Results - Metric: {metric:.4f}, Time: {aggr_time:.2f}s")
        self.logger.info(f"Attention Weights Stats - Mean: {attention_weights.mean().item():.4f}, Std: {attention_weights.std().item():.4f}")

        return metric, aggr_time

import networkx as nx
import numpy as np
import config
import time
from torch_geometric.data import Data
from collections import defaultdict
from tqdm import tqdm

from utils.dataset_utils import *
from utils.utils import *
from utils import utils, dataset_utils
from pipeline.Shard_based_pipeline import Shard_based_pipeline
from task import get_trainer

from unlearning.unlearning_methods.SGEraser.partition import GraphPartition
from unlearning.unlearning_methods.SGEraser.aggregate import Aggregator

# from unlearning.unlearning_methods.GraphEraser.aggregation import Aggregator
# from unlearning.unlearning_methods.GraphEraser.partition import GraphPartition

class sgeraser(Shard_based_pipeline):
    
    def __init__(self, args, logger, model_zoo):
        super().__init__(args,logger,model_zoo)
        self.args = args
        self.logger = logger
        self.model_zoo = model_zoo
        self.affected_shard = []
    
    def gen_train_graph(self):
        if self.args['downstream_task'] != "graph":
            edge_index = self.data.edge_index.detach().cpu().numpy()
            if self.args['downstream_task'] == "node":
                test_edge_indices = np.logical_or(np.isin(edge_index[0], self.data.test_indices),
                                                np.isin(edge_index[1], self.data.test_indices))
                train_edge_indices = np.logical_not(test_edge_indices)
                edge_index_train = edge_index[:, train_edge_indices]
            else:
                edge_index_train = self.data.train_edge_index.detach().cpu().numpy()
            self.train_graph = nx.Graph()
            self.train_graph.add_nodes_from(self.data.train_indices)
            # # use largest connected graph as train graph
            # if self.args['is_prune']:
            #     self._prune_train_set()
            # # reconstruct a networkx train graph
            for u, v in np.transpose(edge_index_train):
                self.train_graph.add_edge(u, v)
            self.logger.info("After edge deletion. train graph  #.Nodes: %f, #.Edges: %f" % (
                self.train_graph.number_of_nodes(), self.train_graph.number_of_edges()))
            self.logger.info("After edge deletion. train data  #.Nodes: %f, #.Edges: %f" % (
                self.data.num_nodes, self.data.num_edges))
            save_train_data(self.logger,self.data,config.train_data_file)
            save_train_graph(self.logger,self.train_graph,config.train_graph_file)
        else:
            self.data = copy.deepcopy(self.model_zoo.data)
            train_dataset = [self.data[i] for i in self.data.train_indices]
            test_dataset = [self.data[i] for i in self.data.test_indices]
            self.train_graph = None
            self.data = [train_dataset,test_dataset]
            save_train_data(self.logger,self.data,config.train_data_file)
            save_train_graph(self.logger,self.train_graph,config.train_graph_file)
    
    def graph_partition(self):
        if self.args['is_partition']:
            self.logger.info('graph partitioning')
            start_time = time.time()
            partition = GraphPartition(self.logger, self.args,self.train_graph, self.data,model_zoo = self.model_zoo)
            self.community_to_node = partition.graph_partition()
            partition_time = time.time() - start_time
            self.logger.info("Partition cost %s seconds." % partition_time)
            self.avg_partition_time[self.run]  = partition_time

            save_community_data(self.logger,self.community_to_node,config.community_path)
        else:
            self.community_to_node = load_community_data(self.logger,config.community_path)

        self.logger.info(partition)
    
    def generate_shard_data(self):
        """
        This function is designed to generate shard data based on the partitioned graph and the specified downstream task.
        """
        if self.args["downstream_task"] != "graph":
            self.shard_path = config.shard_file
            self.shard_data = {}
            # test_edge_index = torch.tensor(utils.filter_edge_index_1(self.data,self.data.test_indices))
            
            for shard in range(self.args['num_shards']):
                train_shard_indices = list(self.community_to_node[shard])
                shard_indices = np.union1d(train_shard_indices, self.data.test_indices)
                if self.args["downstream_task"]=="node":
                    x = self.data.x[shard_indices]
                    edge_index = utils.filter_edge_index_1(self.data, shard_indices)
                    y = self.data.y[shard_indices]
                    data = Data(x=x, edge_index=torch.from_numpy(edge_index), y=y)
                    data.train_mask = torch.from_numpy(np.isin(shard_indices, train_shard_indices))
                    data.test_mask = torch.from_numpy(np.isin(shard_indices, self.data.test_indices))
                else:
                    x = self.data.x
                    train_edge_index = torch.from_numpy(utils.filter_edge_index_3(self.data,shard_indices))
                    test_edge_index = self.data.test_edge_index
                    edge_index = torch.cat([train_edge_index.cuda(),test_edge_index.cuda()],dim=1)
                    y = self.data.y
                    data = Data(x=x, edge_index=edge_index, y=y)
                    data.train_edge_index = train_edge_index
                    data.test_edge_index = test_edge_index
                
                # if self.args["base_model"] == "SIGN":
                #     data = SIGN(self.args["GNN_layer"])(data)
                #     data.xs = [data.x] + [data[f'x{i}'] for i in range(1, self.args["GNN_layer"] + 1)]
                #     # data.xs = torch.tensor([x.detach().numpy() for x in data.xs]).cuda()
                #     data.xs = torch.stack(data.xs).cuda()
                #     data.xs = data.xs.transpose(0, 1)

                self.shard_data[shard] = data
                # self.logger.info(data)
            save_shard_data(self.logger,self.shard_data,self.shard_path)
        else:
            self.shard_path = config.shard_file
            self.shard_data = {}
            for community_id, graphs in self.community_to_node.items():
                self.shard_data[community_id] = [self.data[0][i] for i in graphs]
            for shard,train_data in self.shard_data.items():
                self.shard_data[shard] = [train_data,self.data[1]]
            save_shard_data(self.logger,self.shard_data,self.shard_path)

    def load_data(self):
        self.shard_data = dataset_utils.load_shard_data(self.logger)
        self.train_data = dataset_utils.load_saved_data(self.logger,config.train_data_file)
        self.unlearned_shard_data = self.shard_data
        self.logger.info(self.shard_data)
    
    def determine_target_model(self):
        """
        This function is designed to determine the target model for the unlearning process based on the specified downstream task.
        """
        self.target_model = get_trainer(self.args, self.logger, self.model_zoo.model,self.data)
    
    def train_shard_model(self):
        self.train_target_models(self.run)
    
    def aggregate_shard_model(self):
        aggregate_f1_score = self.aggregate(self.run)
        if self.args["poison"] and self.args["unlearn_task"]=="edge":
            self.poison_f1[self.run] = aggregate_f1_score
    
    def generate_requests(self):
        """
        This function is designed to generate unlearning requests, and record the unlearning indices or edges.
        """
        self.load_preprocessed_data()
        if self.args["downstream_task"] == "graph":
            return
        if self.args["unlearn_task"] == "node":
            path_un = config.unlearning_path + "_" + str(self.run) + ".txt"
            if os.path.exists(path_un):
                with open(path_un) as file:
                    self.node_unlearning_indices = [int(line.rstrip()) for line in file]
            else:
                shuffle_num = torch.randperm(self.data.train_indices.size)
                self.node_unlearning_indices = self.data.train_indices[shuffle_num][:self.args["num_unlearned_nodes"]]
                
                with open(path_un,mode="w") as file:
                    for node in self.node_unlearning_indices:
                        file.write(str(node) + '\n')
            # self.logger.info(self.node_unlearning_indices)
        elif self.args["unlearn_task"] == "edge":
            path_un_edge = config.unlearning_edge_path + "_" + str(self.run) + ".txt"
            if os.path.exists(path_un_edge):
                self.unlearning_edges = np.loadtxt(path_un_edge, dtype=int).T
            else:
                train_edges = np.array(self.data.train_edge_index)
                shuffle_num = torch.randperm(self.train_edges.shape[1])
                num_unlearned_edges = int(train_edges.shape[1] * self.args["unlearn_ratio"])
                self.unlearning_edges = train_edges[:, shuffle_num][:, :num_unlearned_edges]
                np.savetxt(path_un_edge, self.unlearning_edges.T, fmt="%d")
                
        elif self.args["unlearn_task"] == "feature":
            path_un = config.unlearning_path + "_" + str(self.run) + ".txt"
            if os.path.exists(path_un):
                with open(path_un) as file:
                    self.node_unlearning_indices = [int(line.rstrip()) for line in file]
            else:
                shuffle_num = torch.randperm(self.data.train_indices.size)
                self.node_unlearning_indices = self.data.train_indices[shuffle_num][:self.args["num_unlearned_nodes"]]
                with open(path_un,mode="w") as file:
                    for node in self.node_unlearning_indices:
                        file.write(str(node) + '\n')
    
    
    
    def unlearn(self):
        start_time = time.time()
        if self.args["downstream_task"] != "graph":
            if self.args["unlearn_task"] == "node":
                self.graph_node_unlearning_request_respond(self.node_unlearning_indices)
            elif self.args["unlearn_task"] == "edge":
                self.graph_edge_unlearning_request_respond(self.unlearning_edges)
            elif self.args["unlearn_task"] == "feature":
                self.graph_feature_unlearning_request_respond(self.node_unlearning_indices)
            self.average_f1[self.run] = self.f1_score

        else:
            self.graph_graph_unlearning_request_respond()
            for shard in self.affected_shard:
                shard = int(shard)
                suffix = "_unlearned"
                self._train_shard_model(shard, suffix)

            aggregate_acc = self.aggregate(self.run)
            self.average_acc[self.run] = aggregate_acc
        unlearning_time = time.time() - start_time
        self.avg_unlearning_time[self.run] = unlearning_time
        self.logger.info("unlearning_time:{}".format(unlearning_time))
    
    def attack_unlearning(self):
        """
        Performs attack-based unlearning based on specified tasks.
        """
        if self.args["downstream_task"] == "graph":
            return
        if self.args["unlearn_task"] == "node":
            self.logger.info("start cal AUC")
            self.attack_graph_unlearning(self.average_auc)
    
    def train_target_models(self, run):
        """
        Trains the target models based on the provided run configuration.
        """
        if self.args['is_train_target_model']:
            self.logger.info('training target models')

            self.time = {}
            for shard in range(self.args['num_shards']):
                self.time[shard] = self._train_model(run, shard)
                self.avg_training_time[self.run] += self.time[shard]
            self.avg_training_time[self.run] = self.avg_training_time[self.run]/ self.args['num_shards']/self.args["num_epochs"]

    def aggregate(self, run):
        self.logger.info('aggregating submodels')

        # posteriors, true_label = self.generate_posterior()
        aggregator = Aggregator(run, self.target_model, self.train_data, self.unlearned_shard_data, self.args,self.logger,self.affected_shard)
        aggregator.generate_posterior()
        self.aggregate_f1_score = aggregator.aggregate(self.data)

        self.logger.info("Final Test F1: %s" % (self.aggregate_f1_score,))
        return self.aggregate_f1_score
    
    def attack_graph_unlearning(self,average_auc):
        """
        Performs an attack to evaluate the effectiveness of graph unlearning.
        This function loads unlearned node indices from a specified path, queries the target model to obtain
        posterior probabilities for both member (positive) and non-member (negative) samples, and evaluates
        the attack's performance using the average AUC metric.
        """
        # load unlearned indices
        path_un = config.unlearning_path + "_" + str(self.run) + ".txt"
        with open(path_un) as file:
            unlearned_indices = [int(line.rstrip()) for line in file]

        unlearned_indices = unlearned_indices[:100]
        # member sample query, label as 1
        positive_posteriors = self._query_target_model(unlearned_indices, unlearned_indices)
        # non-member sample query, label as 0
        # negative_posteriors = self._query_target_model(self.data.test_indices[0:self.args["num_unlearned_nodes"]],
        #                                                self.data.test_indices[0:self.args["num_unlearned_nodes"]])
        negative_posteriors = self._query_target_model(self.data.test_indices[0:100],
                                                       self.data.test_indices[0:100])
        
        # evaluate attack performance, train multiple shadow models, or calculate posterior entropy, or directly calculate AUC.
        self.evaluate_attack_performance(positive_posteriors, negative_posteriors,average_auc)

    def _train_model(self, run, shard):
        """
        Trains the target model using the specified run and data shard.
        This method logs the training initiation, assigns the unlearned shard data to the target model, and sets the model to training mode. It measures the training duration, saves the updated model, and returns the time taken for the training process.
        """
        self.logger.info('training target models, run %s, shard %s' % (run, shard))

        start_time = time.time()
        self.target_model.data = self.unlearned_shard_data[shard]
        # print("train_data:",self.target_model.data.edge_index)
        self.target_model.train()


        #nodeClassifier = NodeClassifier(self.args, self.target_model.data, self.model_zoo, self.logger)
        train_time = time.time() - start_time
        save_target_model(self.logger,self.args,run, self.target_model, shard)
        
        return train_time
    
    def load_preprocessed_data(self):
        """
        Loads and prepares preprocessed data for the model based on the specified downstream task.
        This method retrieves shard data, training data, and the training graph. It also handles the train-test split,
        loads community-to-node mappings, and initializes the target model for node classification or other tasks.
        """
        if self.args["downstream_task"] != "graph":
            self.shard_data = dataset_utils.load_shard_data(self.logger)
            # self.raw_data = self.original_data.load_data()
            self.train_data = dataset_utils.load_saved_data(self.logger,config.train_data_file)
            self.train_graph = dataset_utils.load_train_graph(self.logger)
            data = dataset_utils.load_train_test_split(self.logger)
            self.train_indices, self.test_indices = data.train_indices,data.test_indices
            self.community_to_node = dataset_utils.load_community_data(self.logger)
            num_feats = self.train_data.num_features
            num_classes = len(self.train_data.y.unique())
            #9.20
            # self.target_model = NodeClassifier(self.args,self.shard_data,self.model_zoo,self.logger)
            self.target_model = get_trainer(self.args,self.logger,self.model_zoo.model,self.shard_data)
    
    def graph_node_unlearning_request_respond(self, node_unlearning_request=None):
        """
        Processes node unlearning requests by removing specified nodes from the training graph,
        updating data shards, and retraining affected models. This function handles the reindexing
        of node IDs, updates training and testing masks, manages shard data after unlearning, and
        optionally repartitions the graph before retraining shard models.
        """
        # reindex the node ids
        self.node_to_com = dataset_utils.c2n_to_n2c(self.args,self.community_to_node)
        train_indices_prune = list(self.node_to_com.keys())

        if len(node_unlearning_request) == 0:
            # generate node unlearning requests
            node_unlearning_indices = np.random.choice(train_indices_prune, self.args['num_unlearned_nodes'])
        else:
            node_unlearning_indices = np.array([node_unlearning_request])[0]
        self.num_unlearned_edges = 0
        self.unlearning_indices = defaultdict(list)
        for node in node_unlearning_indices:
            node = int(node)
            node_key = self.node_to_com.get(node)
            if node_key is not None:
                self.unlearning_indices[node_key].append(node)
            else:
                # 处理键不存在的情况，可能需要打印一些信息或者采取其他措施
                print(f"The key {node} does not exist in the dictionary.")

            # unlearning_indices[node_to_com[node]].append(node)

        # delete a list of revoked nodes from train_graph
        self.train_graph.remove_nodes_from(node_unlearning_indices)

        # delete the revoked nodes from train_data
        # by building unlearned data from unlearned train_graph
        self.train_data.train_mask = torch.from_numpy(np.isin(np.arange(self.train_data.num_nodes), self.train_indices))
        self.train_data.test_mask = torch.from_numpy(
            np.isin(np.arange(self.train_data.num_nodes), np.append(self.test_indices, node_unlearning_indices)))

        # delete the revoked nodes from shard_data
        self.shard_data_after_unlearning = {}
        for shard in range(self.args["num_shards"]):
            train_shard_indices = list(self.community_to_node[shard])
            # node unlearning
            train_shard_indices = np.setdiff1d(train_shard_indices, self.unlearning_indices[shard])
            shard_indices = np.union1d(train_shard_indices, self.test_indices)

            x = self.train_data.x[shard_indices]
            y = self.train_data.y[shard_indices]
            edge_index = utils.filter_edge_index_1(self.train_data, shard_indices)
            
            edge_index_set = set(tuple(edge_index[:, i].tolist()) for i in range(edge_index.shape[1]))
            test_edge_index = torch.tensor(utils.filter_edge_index_1(self.data,self.data.test_indices))
            test_edge_index_set = set(tuple(test_edge_index[:, i].tolist()) for i in range(test_edge_index.shape[1]))
            train_edge_index_set = edge_index_set - test_edge_index_set
            train_edge_index = torch.tensor(list(train_edge_index_set)).T
            
            data = Data(x=x, edge_index=torch.from_numpy(edge_index), y=y)
            
            # if self.args["base_model"] == "SIGN":
            #     data = SIGN(self.args["GNN_layer"])(data)
            #     data.xs = [data.x] + [data[f'x{i}'] for i in range(1, self.args["GNN_layer"] + 1)]
            #     # data.xs = torch.tensor([x.detach().numpy() for x in data.xs]).cuda()
            #     data.xs = torch.stack(data.xs).cuda()
            #     data.xs = data.xs.transpose(0, 1)
            data.train_mask = torch.from_numpy(np.isin(shard_indices, train_shard_indices))
            data.test_mask = torch.from_numpy(np.isin(shard_indices, self.test_indices))
            data.train_edge_index = train_edge_index
            data.test_edge_index = test_edge_index
            # utils.get_inductive_edge(data)
            self.logger.info(data)
            self.shard_data_after_unlearning[shard] = data
            self.num_unlearned_edges += self.shard_data[shard].num_edges - self.shard_data_after_unlearning[
                shard].num_edges

            # find the affected shard model
            if self.shard_data_after_unlearning[shard].num_nodes != self.shard_data[shard].num_nodes:
                self.affected_shard.append(shard)

        dataset_utils.save_unlearned_data(self.logger,self.train_graph, 'train_graph')
        dataset_utils.save_unlearned_data(self.logger,self.train_data, 'train_data')
        dataset_utils.save_unlearned_data(self.logger,self.shard_data_after_unlearning, 'shard_data')
        self.unlearned_shard_data = self.shard_data_after_unlearning

        # retrain the correponding shard model
        # if not self.args['repartition']:
        #     for shard in self.affected_shard:
        #         tmp = ""
        #         for node_id in self.unlearning_indices[shard]:
        #             tmp += str(node_id)
        #             tmp += "&"
        #         tmp = tmp[0:-1]
        #         suffix = "_unlearned_" + str(tmp)
        #         self._train_shard_model(shard, suffix)
        if not self.args['repartition']:
            for shard in self.affected_shard:
                suffix = "_unlearned"
                self._train_shard_model(shard, suffix)

        # (if re-partition, re-partition the remaining graph)
        # re-train the shard model, save model and optimal weight score
        if self.args['repartition']:
            suffix = "_repartition_unlearned_" + str(node_unlearning_indices[0])
            self._repartition(suffix)
            for shard in range(self.args["num_shards"]):
                self._train_shard_model(shard, suffix)


        f1 = self.aggregate(self.run)
        # self.logger.info("F1: {}".format(f1))
        self.f1_score = f1
    
    def graph_edge_unlearning_request_respond(self, all_edges_to_remove):
        """
        Processes an edge unlearning request by removing specified edges from the graph.
        """
        self.node_to_com = dataset_utils.c2n_to_n2c(self.args, self.community_to_node)
        self.num_unlearned_edges = 0
        self.shard_data_after_unlearning = {}
        self.affected_shard = []  # 确保每次调用都重置
        
        for shard in range(self.args["num_shards"]):
            train_shard_indices = list(self.community_to_node[shard])
            shard_indices = np.union1d(train_shard_indices, self.test_indices)
            
            # 确保 shard_indices 是排序且唯一的
            shard_indices = np.unique(shard_indices)
            
            if self.args["downstream_task"] == "edge":
                x = self.train_data.x
            else:
                x = self.train_data.x[shard_indices]
            
            y = self.train_data.y[shard_indices]
            
            # 过滤训练边
            train_edge_index = utils.filter_edge_index_3(self.train_data, shard_indices, all_edges_to_remove)
            
            # 也过滤测试边，使用相同的节点映射
            if hasattr(self.train_data, 'test_edge_index'):
                # 创建测试数据的副本
                test_data_copy = type(self.train_data)()
                test_data_copy.train_edge_index = self.train_data.test_edge_index
                test_edge_index = utils.filter_edge_index_3(test_data_copy, shard_indices, None)
            else:
                test_edge_index = np.empty((2, 0), dtype=np.int64)
            
            # 合并训练和测试边
            edge_index = np.concatenate((train_edge_index, test_edge_index), axis=1)
            
            # 验证边索引的范围
            if edge_index.size > 0:
                max_node_idx = edge_index.max()
                if max_node_idx >= len(shard_indices):
                    print(f"Error in shard {shard}: max node index {max_node_idx} >= num nodes {len(shard_indices)}")
                    # 调试信息
                    print(f"shard_indices shape: {shard_indices.shape}")
                    print(f"edge_index shape: {edge_index.shape}")
                    print(f"edge_index max: {edge_index.max()}")
                    # 修正：重新映射边索引
                    unique_nodes = np.unique(edge_index.flatten())
                    if len(unique_nodes) > len(shard_indices):
                        print(f"Warning: {len(unique_nodes)} unique nodes in edges but only {len(shard_indices)} in shard_indices")
            
            data = Data(x=x, edge_index=torch.from_numpy(edge_index).long(), y=y)
            
            data.train_mask = torch.from_numpy(np.isin(shard_indices, train_shard_indices))
            data.test_mask = torch.from_numpy(np.isin(shard_indices, self.test_indices))
            data.train_edge_index = torch.from_numpy(train_edge_index).long()
            data.test_edge_index = torch.from_numpy(test_edge_index).long()
            
            print(f"Shard {shard}: num_nodes={data.num_nodes}, num_edges={data.num_edges}")
            
            self.shard_data_after_unlearning[shard] = data
            
            # 计算删除的边数
            original_num_edges = self.shard_data[shard].num_edges if hasattr(self, 'shard_data') else 0
            self.num_unlearned_edges += original_num_edges - data.num_edges
            
            # 检查是否有边被删除
            if hasattr(self, 'shard_data') and data.num_edges != self.shard_data[shard].num_edges:
                self.affected_shard.append(shard)
        
        # 保存数据和训练模型
        if hasattr(self, 'train_graph'):
            dataset_utils.save_unlearned_data(self.logger, self.train_graph, 'train_graph')
        if hasattr(self, 'train_data'):
            dataset_utils.save_unlearned_data(self.logger, self.train_data, 'train_data')

        dataset_utils.save_unlearned_data(self.logger, self.shard_data_after_unlearning, 'shard_data')
        self.unlearned_shard_data = self.shard_data_after_unlearning

        for shard in self.affected_shard:
            print(f"Retraining affected shard: {shard}")
            suffix = "_unlearned"
            self._train_shard_model(shard, suffix)
        
        f1 = self.aggregate(self.run)
        self.f1_score = f1
        return f1
    
    def graph_feature_unlearning_request_respond(self, node_unlearning_request=None):
        """
        Handles feature unlearning requests by nullifying specified node features. 
        """
        # reindex the node ids
        self.node_to_com = dataset_utils.c2n_to_n2c(self.args,self.community_to_node)
        train_indices_prune = list(self.node_to_com.keys())

        if len(node_unlearning_request) == 0:
            # generate node unlearning requests
            node_unlearning_indices = np.random.choice(train_indices_prune, self.args['num_unlearned_nodes'])
        else:
            node_unlearning_indices = np.array([node_unlearning_request])[0]
        self.num_unlearned_edges = 0
        self.unlearning_indices = defaultdict(list)
        for node in node_unlearning_indices:
            node = int(node)
            node_key = self.node_to_com.get(node)
            if node_key is not None:
                self.unlearning_indices[node_key].append(node)
            else:
                # 处理键不存在的情况，可能需要打印一些信息或者采取其他措施
                print(f"The key {node} does not exist in the dictionary.")

            # unlearning_indices[node_to_com[node]].append(node)

        # delete a list of revoked nodes from train_graph
        self.train_graph.remove_nodes_from(node_unlearning_indices)

        # delete the revoked nodes from train_data
        # by building unlearned data from unlearned train_graph
        self.train_data.train_mask = torch.from_numpy(np.isin(np.arange(self.train_data.num_nodes), self.train_indices))
        self.train_data.test_mask = torch.from_numpy(
            np.isin(np.arange(self.train_data.num_nodes), np.append(self.test_indices, node_unlearning_indices)))

        # delete the revoked nodes from shard_data
        self.shard_data_after_unlearning = {}
        for shard in range(self.args["num_shards"]):
            train_shard_indices = list(self.community_to_node[shard])
            # node unlearning
            # train_shard_indices = np.setdiff1d(train_shard_indices, self.unlearning_indices[shard])
            shard_indices = np.union1d(train_shard_indices, self.test_indices)
            self.train_data.x[self.unlearning_indices[shard]] = torch.zeros_like(self.train_data.x[self.unlearning_indices[shard]])
            x = self.train_data.x[shard_indices]
            
            y = self.train_data.y[shard_indices]
            edge_index = utils.filter_edge_index_1(self.train_data, shard_indices)

            data = Data(x=x, edge_index=torch.from_numpy(edge_index), y=y)
            
            # if self.args["base_model"] == "SIGN":
            #     data = SIGN(self.args["GNN_layer"])(data)
            #     data.xs = [data.x] + [data[f'x{i}'] for i in range(1, self.args["GNN_layer"] + 1)]
            #     # data.xs = torch.tensor([x.detach().numpy() for x in data.xs]).cuda()
            #     data.xs = torch.stack(data.xs).cuda()
            #     data.xs = data.xs.transpose(0, 1)
            data.train_mask = torch.from_numpy(np.isin(shard_indices, train_shard_indices))
            data.test_mask = torch.from_numpy(np.isin(shard_indices, self.test_indices))
            # utils.get_inductive_edge(data)
            self.shard_data_after_unlearning[shard] = data
            self.num_unlearned_edges += self.shard_data[shard].num_edges - self.shard_data_after_unlearning[
                shard].num_edges

            # find the affected shard model
            if self.shard_data_after_unlearning[shard].num_nodes != self.shard_data[shard].num_nodes:
                self.affected_shard.append(shard)

        dataset_utils.save_unlearned_data(self.logger,self.train_graph, 'train_graph')
        dataset_utils.save_unlearned_data(self.logger,self.train_data, 'train_data')
        dataset_utils.save_unlearned_data(self.logger,self.shard_data_after_unlearning, 'shard_data')
        self.unlearned_shard_data = self.shard_data_after_unlearning

        # retrain the correponding shard model
        # if not self.args['repartition']:
        #     for shard in self.affected_shard:
        #         tmp = ""
        #         for node_id in self.unlearning_indices[shard]:
        #             tmp += str(node_id)
        #             tmp += "&"
        #         tmp = tmp[0:-1]
        #         suffix = "_unlearned_" + str(tmp)
        #         self._train_shard_model(shard, suffix)
        if not self.args['repartition']:
            for shard in self.affected_shard:
                suffix = "_unlearned"
                self._train_shard_model(shard, suffix)

        # (if re-partition, re-partition the remaining graph)
        # re-train the shard model, save model and optimal weight score
        if self.args['repartition']:
            suffix = "_repartition_unlearned_" + str(node_unlearning_indices[0])
            self._repartition(suffix)
            for shard in range(self.args["num_shards"]):
                self._train_shard_model(shard, suffix)


        f1 = self.aggregate(self.run)
        # self.logger.info("F1: {}".format(f1))
        self.f1_score = f1
    
    def evaluate_shard_data(self):
        graph = self.train_graph
        partition = self.community_to_node

        node2comm = {}
        for comm_id, nodes in partition.items():
            for node in nodes:
                node2comm[node] = comm_id
        
        N = graph.number_of_nodes()
        m = graph.number_of_edges()
        if m == 0:
            modularity = 0.0
        degrees = dict(graph.degree())
        modularity = 0.0
        for u, v in graph.edges():
            if u == v:
                continue
            if node2comm[u] == node2comm[v]:
                modularity += 1.0 - (degrees[u] * degrees[v]) / (2 * m)

        modularity /= (2 * m)

        adj = nx.adjacency_matrix(graph)
        nodes = list(graph.nodes())
        node_idx = {node: i for i,node in enumerate(nodes)}
        total_cut = 0.0
        num_communities = len(partition)
        for comm_id, S in partition.items():
            s_idx = [node_idx[node] for node in S]
            not_s_idx = [i for i in range(len(nodes)) if i not in s_idx]
            cut = adj[s_idx, :][:, not_s_idx].sum()
            vol_S = adj[s_idx, :].sum()
            if vol_S == 0:
                vol_S = 1e-8
            vol_not_S = adj[not_s_idx, :].sum()
            if vol_not_S == 0:
                vol_not_S = 1e-8
            total_cut += (cut / vol_S) + (cut / vol_not_S)
        normalized_cut = total_cut / num_communities

        community_sizes = [len(nodes) for nodes in partition.values()]
        num_communities = len(community_sizes)
        
        if num_communities <= 1:
            balance_score = 0.0
        
        total_nodes = sum(community_sizes)
        avg_size = total_nodes / num_communities

        absolute_deviations = [abs(size - avg_size) for size in community_sizes]
        sum_deviations = sum(absolute_deviations)
        max_possible_deviation = total_nodes - avg_size
        balance_score = sum_deviations / (2 * max_possible_deviation)

        self.modularity = modularity
        self.normalized_cut = normalized_cut
        self.balance = balance_score
    
    def _train_shard_model(self, shard, suffix="_unlearned"):
        """
        Trains a shard-specific model using the unlearned training data.
        """
        self.logger.info('training target models, shard %s' % shard)

        # load shard data
        self.target_model.data = self.shard_data_after_unlearning[shard]
        print("unlearned train data:",self.shard_data_after_unlearning[shard])
        # retrain shard model
        self.target_model.train()
        # auc = self.target_model.evaluate()
        # print("auc:",auc)
        # replace shard model
        device=torch.device("cuda" if torch.cuda.is_available() else 'cpu')
        self.target_model.device = device
        dataset_utils.save_target_model(self.logger,self.args, self.run, self.target_model, shard, suffix)
        # self.data_store.save_unlearned_target_model(0, self.target_model, shard, suffix)
    
    def _query_target_model(self, unlearned_indices, test_indices):
        """
        Queries the target model to obtain posterior probabilities for specified indices.
        This function loads the unlearned training data and aggregates posterior
        probabilities from the target model's submodels for each index in 
        `unlearned_indices`. Depending on the configuration, it may also perform
        repartitioning of shard data and collect additional posterior probabilities.
        """
        # load unlearned data
        train_data = dataset_utils.load_unlearned_data(self.logger,'train_data')
        # load optimal weight score
        # optimal_weight=self.data_store.load_optimal_weight(0)

        # calculate the final posterior, save as attack feature
        self.logger.info('aggregating submodels')
        posteriors_a, posteriors_b, posteriors_c = [], [], []

        for i in tqdm(unlearned_indices, desc="MIA Progress"):
            community_to_node = dataset_utils.load_community_data(self.logger,config.load_community_data,'')
            shard_data = self._generate_unlearned_repartitioned_shard_data(train_data, community_to_node, int(i))

            posteriors_a.append(self._generate_posteriors(shard_data, ''))

            shard_num = self.node_to_com.get(i)
            posteriors_b.append(self._generate_posteriors_unlearned(shard_data))

            if self.args['repartition']:
                suffix = "_repartition_unlearned_" + str(i)
                community_to_node = dataset_utils.load_community_data(self.logger,config.load_community_data,suffix)
                shard_data = self._generate_unlearned_repartitioned_shard_data(train_data, community_to_node,
                                                                               int(i))
                suffix = "_repartition_unlearned_" + str(i)
                posteriors_c.append(self._generate_posteriors(shard_data, suffix))
        return posteriors_a, posteriors_b, posteriors_c
    
    def _generate_unlearned_repartitioned_shard_data(self, train_data, community_to_node, test_indices):
        """
        Generates unlearned and repartitioned shard data for training.
        This function partitions the training data into multiple shards based on the provided community-to-node mapping.
        For each shard, it combines the training shard indices with the test indices to create a subset of the data.
        It processes the subset by filtering the relevant edges and preparing the data for the specified base model.
        """
        # self.logger.info('generating shard data')

        shard_data = {}
        for shard in range(self.args['num_shards']):
            train_shard_indices = list(community_to_node[shard])
            shard_indices = np.union1d(train_shard_indices, test_indices)

            x = self.train_data.x[shard_indices]
            y = self.train_data.y[shard_indices]
            edge_index = utils.filter_edge_index_1(train_data, shard_indices)

            data = Data(x=x, edge_index=torch.from_numpy(edge_index), y=y)
            # if self.args["base_model"] == "SIGN":
            #     data = SIGN(self.args["GNN_layer"])(data)
            #     data.xs = [data.x] + [data[f'x{i}'] for i in range(1, self.args["GNN_layer"] + 1)]
            #     # data.xs = torch.tensor([x.detach().numpy() for x in data.xs]).cuda()
            #     data.xs = torch.stack(data.xs).cuda()
            #     data.xs = data.xs.transpose(0, 1)
            data.train_mask = torch.from_numpy(np.isin(shard_indices, train_shard_indices))
            data.test_mask = torch.from_numpy(np.isin(shard_indices, test_indices))

            shard_data[shard] = data

        # self.data_store.save_unlearned_data(shard_data, 'shard_data_repartition')
        return shard_data
    
    def _generate_posteriors(self, shard_data, suffix):
        """
        Generates and aggregates posterior distributions across data shards.
        This method iterates over the specified number of data shards, loading the target model for each shard, 
        and computing the posterior distribution using the target model. 
        It then aggregates all posterior distributions by concatenating them and computing their mean.
        """
        posteriors = []
        for shard in range(self.args['num_shards']):
            # self.target_model.model.reset_parameters()
            dataset_utils.load_target_model(self.logger,self.args, self.run, self.target_model, shard, suffix)
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.target_model.model = self.target_model.model.to(self.device)
            self.target_model.data = shard_data[shard].to(self.device)

            # if self.args['base_model'] == "SAGE":
            #     posteriors.append(self.target_model.posterior())
            # else:
            #9.20
            # posteriors.append(self.target_model.posterior_other())
            posteriors.append(self.target_model.posterior())
        return torch.mean(torch.cat(posteriors, dim=0), dim=0)
    
    def _generate_posteriors_unlearned(self, shard_data):
        """
        Generates and returns the averaged posterior probabilities for each shard of the dataset after unlearning.
        This function iterates over all data shards and determines whether each shard is affected by the unlearning process.
        For affected shards, it loads the corresponding unlearned model; otherwise, it loads the standard model. 
        """
        posteriors = []
        for shard in range(self.args['num_shards']):
            if shard in self.affected_shard:
                suffix = "_unlearned"
                # load the retrained the shard model
                dataset_utils.load_target_model(self.logger,self.args,self.run, self.target_model, shard, suffix)
            else:
                # self.target_model.model.reset_parameters()
                # load unaffected shard model
                dataset_utils.load_target_model(self.logger,self.args,self.run, self.target_model, shard, '')
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.target_model.model = self.target_model.model.to(self.device)
            self.target_model.data = shard_data[shard].to(self.device)
            # if self.args['base_model'] == "SAGE":
            #     posteriors.append(self.target_model.posterior())
            # else:
            #9.20
            # posteriors.append(self.target_model.posterior_other())
            posteriors.append(self.target_model.posterior())

        return torch.mean(torch.cat(posteriors, dim=0), dim=0)
    
    def evaluate_attack_performance(self, positive_posteriors, negative_posteriors,average_auc):
        """
        Evaluates the performance of attack models using posterior probabilities.
        This function constructs attack data by combining positive and negative posterior probabilities, calculates the L2 distance between different model posteriors, and evaluates the attack performance by computing the Area Under the Curve (AUC) metrics. The AUC results for each attack model are logged, and the primary attack AUC is stored in the provided average_auc dictionary.
        """
        # constrcut attack data
        label = torch.cat((torch.ones(len(positive_posteriors[0])), torch.zeros(len(negative_posteriors[0]))))
        data={}
        for i in range(2):
             data[i] = torch.cat((torch.stack(positive_posteriors[i]), torch.stack(negative_posteriors[i])),0)

        # calculate l2 distance
        model_b_distance = self._calculate_distance(data[0], data[1])
        # directly calculate AUC with feature and labels
        attack_auc_b = self.evaluate_attack_with_AUC(model_b_distance, label)
        attack_auc_c = 0
        if self.args['repartition']:
            model_c_distance = self._calculate_distance(data[0], data[2])
            attack_auc_c = self.evaluate_attack_with_AUC(model_c_distance, label)

        self.logger.info("Attack_Model_B AUC: %s | Attack_Model_C AUC: %s" % (attack_auc_b, attack_auc_c))
        average_auc[self.run] = attack_auc_b
    
    def _calculate_distance(self, data0, data1, distance='l2_norm'):
        """
        Calculate the distance between two datasets using the specified metric.
        This method computes the distance between corresponding elements of `data0` and `data1`
        based on the chosen distance metric. Supported metrics include:
        - 'l2_norm': Calculates the Euclidean (L2) norm between each pair of elements.
        - 'direct_diff': Computes the direct difference between elements.
        """
        if distance == 'l2_norm':
            return np.array([np.linalg.norm(data0[i] - data1[i]) for i in range(len(data0))])
        elif distance == 'direct_diff':
            return data0 - data1
        else:
            raise Exception("Unsupported distance")
    
    def evaluate_attack_with_AUC(self, data, label):
        """
        Calculates the ROC AUC score to evaluate attack performance.
        This function computes the AUC score to assess the effectiveness of an attack by comparing the predicted data against the true labels.
        """
        from sklearn.metrics import roc_auc_score
        self.logger.info("Directly calculate the attack AUC")
        return roc_auc_score(label, data.reshape(-1, 1))
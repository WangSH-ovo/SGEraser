import random
import numpy as np
from collections import deque

class GraphPartition:
    def __init__(self, logger, args, graph, dataset=None, model_zoo=None):
        self.logger = logger
        self.args = args
        self.graph = graph
        self.dataset = dataset
        self.model_zoo = model_zoo
        self.num_shards = self.args['num_shards']
        self.predefined_seeds = self.args.get('predefined_seeds', None)

        self.original_nodes = list(self.graph.nodes())
        self.num_nodes = len(self.original_nodes)
        self.node2id = {node: idx for idx, node in enumerate(self.original_nodes)}
        self.id2node = {idx: node for node, idx in self.node2id.items()}
        
        self.adj = {idx: [] for idx in range(self.num_nodes)}
        for u, v in self.graph.edges():
            u_id = self.node2id[u]
            v_id = self.node2id[v]
            self.adj[u_id].append(v_id)
            self.adj[v_id].append(u_id)
        for idx in self.adj:
            self.adj[idx] = list(set(self.adj[idx]))

    def _sample_seeds(self):
        if self.predefined_seeds is not None and len(self.predefined_seeds) >= self.num_shards:
            seed_nodes = random.sample(self.predefined_seeds, self.num_shards)
            return [self.node2id[node] for node in seed_nodes]

        node_degrees = [(idx, len(self.adj[idx])) for idx in range(self.num_nodes)]
        degrees = [deg for _, deg in node_degrees]
        total_deg = sum(degrees)
        if total_deg == 0:
            return random.sample(range(self.num_nodes), self.num_shards)

        probabilities = [deg / total_deg for deg in degrees]
        seed_ids = np.random.choice(range(self.num_nodes), size=self.num_shards, replace=False, p=probabilities)
        return seed_ids.tolist()

    def _vote_for_subgraph(self, node_id, partitions):
        sub_neighbor_count = {sub_id: 0 for sub_id in range(self.num_shards)}
        total_neighbors = len(self.adj[node_id])
        if total_neighbors == 0:
            return None

        for neighbor_id in self.adj[node_id]:
            for sub_id in range(self.num_shards):
                if neighbor_id in partitions[sub_id]:
                    sub_neighbor_count[sub_id] += 1
                    break

        max_count = max(sub_neighbor_count.values())
        if max_count == 0:
            return None
        candidate_subs = [sub_id for sub_id, count in sub_neighbor_count.items() if count == max_count]
        return random.choice(candidate_subs)

    def graph_partition(self):
        queues = [deque() for _ in range(self.num_shards)]
        partitions = {sub_id: set() for sub_id in range(self.num_shards)}
        visited = set()
        seed_ids = self._sample_seeds()
        for sub_id, seed_id in enumerate(seed_ids):
            queues[sub_id].append(seed_id)
            partitions[sub_id].add(seed_id)
            visited.add(seed_id)
        while any(len(queue) > 0 for queue in queues):
            shuffled_sub_ids = random.sample(range(self.num_shards), self.num_shards)
            for sub_id in shuffled_sub_ids:
                queue = queues[sub_id]
                if len(queue) == 0:
                    continue
                u_id = queue.popleft()
                for v_id in self.adj[u_id]:
                    if v_id not in visited:
                        partitions[sub_id].add(v_id)
                        queue.append(v_id)
                        visited.add(v_id)

        unvisited = set(range(self.num_nodes)) - visited
        for v_id in unvisited:
            if len(self.adj[v_id]) > 0:
                target_sub = self._vote_for_subgraph(v_id, partitions)
                if target_sub is not None:
                    partitions[target_sub].add(v_id)
                    continue
            sub_connections = {}
            for sub_id in range(self.num_shards):
                conn_count = sum(1 for neighbor_id in self.adj[v_id] if neighbor_id in partitions[sub_id])
                sub_connections[sub_id] = conn_count
            
            max_conn = max(sub_connections.values())
            if max_conn > 0:
                candidate_subs = [sub_id for sub_id, conn in sub_connections.items() if conn == max_conn]
                target_sub = random.choice(candidate_subs)
            else:
                target_sub = min(partitions.keys(), key=lambda x: len(partitions[x]))
            
            partitions[target_sub].add(v_id)
        final_partitions = {}
        for sub_id, node_ids in partitions.items():
            final_partitions[sub_id] = [self.id2node[idx] for idx in node_ids]
        
        return final_partitions
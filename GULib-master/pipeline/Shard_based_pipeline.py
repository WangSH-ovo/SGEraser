import numpy as np

BLUE_COLOR = "\033[34m"
RESET_COLOR = "\033[0m"

class Shard_based_pipeline:
    """
    Base class for implementing a shard-based pipeline. This class defines the essential 
    structure and methods required for shard-based operations such as partitioning, training, 
    and unlearning.

    Class Attributes:
        args (dict): A dictionary containing configuration arguments for the pipeline.

        logger (Logger): A logger object for logging information during pipeline execution.

        data (Dataset): A dataset object that provides the data for the pipeline.

        model_zoo (ModelZoo): A model zoo that provides models and related functionality.

        run (int): The current run index.

        num_shards (int): The number of shards (partitions) in the pipeline.

        poison_f1 (np.ndarray): Array to store the poison F1 score for each run.

        average_f1 (np.ndarray): Array to store the average F1 score for each run.

        average_auc (np.ndarray): Array to store the average AUC score for each run.

        average_acc (np.ndarray): Array to store the average accuracy score for graph classification.

        avg_partition_time (np.ndarray): Array to store the average partition time for each run.

        avg_training_time (np.ndarray): Array to store the average training time for each run.

        avg_unlearning_time (np.ndarray): Array to store the average unlearning time for each run.
    """
    def __init__(self,args,logger,model_zoo):
        """
        Initializes the Shard_based_pipeline with the provided arguments, logger, and model zoo.

        Args:

            args (dict): A dictionary containing the configuration parameters. It must include keys like "num_runs" and "num_shards".
            logger (Logger): A logger object used to log runtime information.
            model_zoo (ModelZoo): An object that provides access to models and datasets.
        """
        self.args = args
        self.logger = logger
        self.data = model_zoo.data
        self.model_zoo = model_zoo
        self.run = 0
        self.num_shards = self.args["num_shards"]
        self.poison_f1 = np.zeros(self.args["num_runs"])
        self.average_f1 = np.zeros(self.args["num_runs"])
        self.average_auc = np.zeros(self.args["num_runs"])
        self.average_acc = np.zeros(self.args["num_runs"])
        self.avg_partition_time = np.zeros(self.args["num_runs"])
        self.avg_training_time = np.zeros(self.args["num_runs"])
        self.avg_unlearning_time = np.zeros(self.args["num_runs"])
        self.modularity = np.zeros(self.args["num_runs"])
        self.normalized_cut = np.zeros(self.args["num_runs"])
        self.balance = np.zeros(self.args["num_runs"])
        self.fr = np.zeros(self.args["num_runs"])

        self.average_f1_before_unlearn = np.zeros(self.args["num_runs"])

        pass

    def run_exp(self):
        """
        Executes the experimental pipeline for multiple runs.

        During each run, this method:

        1. Executes the partitioning step.
        2. Trains the shard-based models.
        3. Performs the unlearning step.

        At the end of all runs, logs performance metrics including:

        - Poison F1 Score
        - Unlearn F1 Score
        - Unlearn Accuracy for Graph Classification
        - Average AUC Score
        - Average Partition Time
        - Average Training Time
        - Average Unlearning Time

        """
        for self.run in range(self.args["num_runs"]):
            self.exp_partition()
            self.exp_train()
            self.exp_unlearn()
            self.fr[self.run] = (self.average_f1[self.run] - self.average_f1_before_unlearn[self.run]) / self.average_f1_before_unlearn[self.run]
        
        self.logger.info(
            "{}Performance Metrics:\n"
            " - Forgetting Rate: {:.4f} ± {:.4f}\n"
            " - Modularity: {:.4f} ± {:.4f}\n"
            " - Normalized Cut: {:.4f} ± {:.4f}\n"
            " - Balance: {:.4f} ± {:.4f}\n"
            " - Poison F1 Score: {:.4f} ± {:.4f}\n"
            " - Before Unlearn F1 Score: {:.4f} ± {:.4f}\n"
            " - Unlearn F1 Score: {:.4f} ± {:.4f}\n"
            " - Unlearn Acc for Graph Cls: {:.4f} ± {:.4f}\n"
            " - Average AUC Score: {:.4f} ± {:.4f}\n"
            " - Average Partition Time: {:.4f} ± {:.4f} seconds\n"
            " - Average Training Time: {:.4f} ± {:.4f} seconds\n"
            " - Average Unlearning Time: {:.4f} ± {:.4f} seconds{}".format(
                BLUE_COLOR,
                np.mean(self.fr), np.std(self.fr),
                np.mean(self.modularity), np.std(self.modularity),
                np.mean(self.normalized_cut), np.std(self.normalized_cut),
                np.mean(self.balance), np.std(self.balance),
                np.mean(self.poison_f1), np.std(self.poison_f1),
                np.mean(self.average_f1_before_unlearn), np.std(self.average_f1_before_unlearn),
                np.mean(self.average_f1), np.std(self.average_f1),
                np.mean(self.average_acc), np.std(self.average_auc),
                np.mean(self.average_auc), np.std(self.average_auc),
                np.mean(self.avg_partition_time), np.std(self.avg_partition_time),
                np.mean(self.avg_training_time), np.std(self.avg_training_time),
                np.mean(self.avg_unlearning_time), np.std(self.avg_unlearning_time),
                RESET_COLOR
            )
        )
        self.logger.info(self.avg_partition_time)
        self.logger.info(self.avg_unlearning_time)
    
    def exp_partition(self):
        """
        Basic Data Partition -> *num_shard* shards
        
        Applied for GraphEraser, GraphEevoker
        
        GUIDE with different method.
        """
        self.args["exp"] = "partition"
        self.gen_train_graph()
        self.graph_partition()
        self.generate_shard_data()
        if self.args["unlearning_methods"] != "Retrain":
            self.evaluate_shard_data()
        pass
    
    def exp_train(self):
        """
        Basic Unlearn Training
        
        Get original model
        """
        self.args["exp"] = "unlearning"
        self.load_data()
        self.determine_target_model()
        self.train_shard_model()
        self.aggregate_shard_model()
        pass

    def exp_unlearn(self):
        """
        Evaluate Unlearning and Attack_Unlearning
        """
        self.args["exp"] = "attack_unlearning"
        self.generate_requests()
        f1_before = self.get_current_f1()
        self.average_f1_before_unlearn[self.run] = f1_before
        self.logger.info(f"Run {self.run} - F1 score before unlearning: {f1_before:.4f}")
        self.unlearn()
        self.attack_unlearning()
    
    def get_current_f1(self):
        if self.args["unlearning_methods"] in ["GraphEraser", "SGEraser", "GraphRevoker", "Retrain"]:
            return self.aggregate(self.run)
        elif self.args["unlearning_methods"] == "GUIDE":
            return self.average_f1[self.run]
        else:
            raise NotImplementedError
    
    def evaluate_shard_data(self):
        pass
    
    def gen_train_graph(self):
        pass

    def graph_partition(self):
        pass
        
    def generate_shard_data(self):
        pass
            
    def load_data(self):
        pass
        
    def determine_target_model(self):
        pass

    def train_shard_model(self):
        pass
    
    def aggregate_shard_model(self):
        pass
    
    def generate_requests(self):
        pass
    
    def unlearn(self):
        pass
    
    def attack_unlearning(self):
        pass
    

# SGEraser

## Requirements
    pip install -r requirement.txt

## Run Experiments
    nohup python GULib-master/main.py --cuda 0 --dataset_name cora --base_model GCN --unlearning_methods SGEraser --unlearn_task node --downstream_task node --num_epochs 100 --batch_size 64 > logs/sample.log 2>&1 &
more parameters please refer to the `parameter_parser.py` file. 

## Experimental Results
results in directory `logs`

## Code
SGEraser code in directory `./GULib-master/unlearning/unlearning_methods/SGEraser`

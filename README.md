The repo for DeepTick's group project code.

# How to run the ML pipeline

This part has four scripts. They split the machines, build the features, train the simple baselines and train the tree model. Run every command from the root folder of the repo.

## What you need

- The packages in requirements.txt.
- The raw csv files in the AI2210_EventFlow_Dataset folder.
- The cleaned csv files from the data quality task, for example eventflow_cleaned_train.csv. The word cleaned must be in each file name.

## The three arguments

Every script takes the same three arguments. All three are required.

- data_root_path is the folder the script reads from.
- config_path is the config file in the configs folder with the settings.
- output_path is the folder the script writes to.

The random seed is 2210 and is set in the config files, so the results are the same every time. Make the output folder before you run a script, except for build_baselines, which makes it by itself.

## Step 1: split the machines

```
python -m src.Split_Data.split_data --data_root_path AI2210_EventFlow_Dataset --config_path configs/split_data.json --output_path out/split
```

- data_root_path: the folder with the raw csv files. The script reads eventflow_train.csv from it.
- config_path: the config file with the random seed and the share of machines used for validation (0.2).
- output_path: the folder where the script writes train_ids.csv and val_ids.csv.

The split is by whole machine, so no machine is in both parts. With the raw train file this gives 5200 training machines and 1300 validation machines.

## Step 2: build the features

```
python -m src.ML_Pipeline.featurize_ML --data_root_path <cleaned folder> --config_path configs/featurize_ML.json --output_path out/featurized
```

- data_root_path: the folder with the cleaned train, val and test csv files.
- config_path: the config file that says which features are switched on, their settings and the random seed.
- output_path: the folder where the featurized csv files are written, one for each split.

The features at a row only use the events up to that row. The features we tried and dropped are in the same script, switched off in the config file. To use one again, set its use setting to true.

## Step 3: train the baselines

```
python -m src.ML_Pipeline.build_baselines --data_root_path out/featurized --config_path configs/build_baselines.json --output_path out/baselines
```

- data_root_path: the featurized folder that step 2 wrote.
- config_path: the config file with the list of baselines and the settings of each one.
- output_path: the folder where the script saves one joblib file for each baseline and the score file baselines_log.csv.

## Step 4: train the tree model

```
python -m src.ML_Pipeline.train_ML --data_root_path out/featurized --config_path configs/train_ML.json --output_path out/ml
```

- data_root_path: the featurized folder that step 2 wrote.
- config_path: the config file with the random seed, the history rows used for training and validation, and the settings of the tree model.
- output_path: the folder where the script saves ML_Model.joblib and the training and validation logs.

## Order

- Run step 2 before steps 3 and 4. Steps 3 and 4 can run in any order.
- Step 1 only writes the lists of machine ids. The other steps do not need it.
- utils.py holds the code that all scripts share, for example the log loss and the loading of the files.

## Known problems

- If the data folder has no train, val or test files, the script stops with a KeyError on train and gives no clear message.
- The scores we have so far come from a stand-in for the cleaned data. They must be run again with the real cleaned files.

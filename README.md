## Dataset Preprocessing
```shell
python prepare_sysu.py   # for SYSU-MM01
python prepare_regdb.py  # for RegDB
python prepare_llcm.py  # for LLCM
```
You need to change the file path in the `prepare_sysu(regdb or llcm).py`.


## Training
```shell
bash run_train_sysu.sh   # for SYSU-MM01
bash run_train_regdb.sh  # for RegDB
bash run_train_llcm.sh  # for LLCM
```

## Test
```shell
bash run_test_sysu.sh    # for SYSU-MM01
bash run_test_regdb.sh   # for RegDB
bash run_test_llcm.sh   # for LLCM
```



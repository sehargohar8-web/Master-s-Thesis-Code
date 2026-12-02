Github repository have the following folder

**3D Mesh Reconstruction**
3D Mesh Reconstruction have two folders PU-GAN and D-FAUST.

PU-GAN folder have the following listed folders with its main files.

1). PU-GAN
       configs:-PUGAN1_HASH_GC_setup.conf
                PUGAN1_HASH_setup.conf
                PUGAN1_IGR_Divergence_Loss_setup.conf
                PUGAN1_KAN_setup.conf
                PUGAN1_setup.conf (For IGR)
                PUGAN1_SIREN_setup.conf
                PUGAN2_igr_gc_setup.conf

        Models:-__init__.py
                hash_igr.py
                kan_network.py
                network.py (For IGR)
                sample.py
                siren_network.py

     Notebooks:-HASH_GC_PUGAN.ipynb
                HASH_PUGAN.ipynb
                IGR_GC_PUGAN.ipynb
                IGR_PUGAN.ipynb
                IGR_PUGAN_Divergence_Loss.ipynb
                KAN_PUGAN.ipynb
                SIREN_Experiments.ipynb

 reconstructions:-__init__.py
                clean_mesh.py
                evaluate.py
                prepare_pointcloud.py
                run.py
                
         utils:-__init__.py
                evaluate.py
                general.py
                logger.py
                plots.py

D-FAUST have the following listed folders with its main files.

2). D-FAUST
       configs:-dfaust_hash_gc.conf
                dfaust_setup.conf (For IGR)

      datasets:-_init_.py
                dfaustdataset.py

     Notebooks:-HASH_GC_D-FAUST.ipynb
                IGR_D-FAUST.ipynb

    preprocess:-_init_.py
                dfaust.py

    shapespace:-_init_.py
                eval.py
                evaluate_dfaust_metrics.py
                interpolate.py
                latent_optimizer.py
                prepare_dfaust_gt.py
                train.py

splits:-dfaust:-eval_all.json
                eval_humans.json
                interpolate.json
                test_all.json
                test_humans.json
                test_models.json
                train_all.json
                train_humans.json

         utils:-__init__.py
                evaluate.py
                general.py
                logger.py
                plots.py
               

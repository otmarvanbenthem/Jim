#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus=1
#SBATCH --partition=gpu_h100
#SBATCH --mem=30G
#SBATCH -t 03:00:00
#SBATCH --output=slurm-ET_2L_mult_blackjax_swig_type_blackjax_swig_n_live_1000_n_delete_frac_0_5_num_inner_steps_per_dim_1_num_gibbs_sweeps_5_5_Hz_2048_Hz_Mc_1_219455_snr_30_inj_0013.out

# Silence the JAX cache warning
export PYTHONWARNINGS="ignore:Error writing persistent compilation cache entry:UserWarning"
 
source $HOME/Jim/.venv/bin/activate
cd $HOME/Jim/Otmar_Thesis/
 
start=$SECONDS
jim-run $HOME/Jim/Otmar_Thesis/Job_scripts/SwiG/batch/ET_2L_mult_blackjax_swig_type_blackjax_swig_n_live_1000_n_delete_frac_0_5_num_inner_steps_per_dim_1_num_gibbs_sweeps_5_5_Hz_2048_Hz_Mc_1_219455_snr_30_inj_0013/ET_2L_mult_blackjax_swig_type_blackjax_swig_n_live_1000_n_delete_frac_0_5_num_inner_steps_per_dim_1_num_gibbs_sweeps_5_5_Hz_2048_Hz_Mc_1_219455_snr_30_inj_0013.toml
runtime=$((SECONDS - start))
echo "Python step took $runtime s"
mkdir -p /gpfs/home3/ovbenthem/DATA/new_prior/SwiG/batch/ET_2L_mult_blackjax_swig_type_blackjax_swig_n_live_1000_n_delete_frac_0_5_num_inner_steps_per_dim_1_num_gibbs_sweeps_5_5_Hz_2048_Hz_Mc_1_219455_snr_30_inj_0013
echo "$runtime" > /gpfs/home3/ovbenthem/DATA/new_prior/SwiG/batch/ET_2L_mult_blackjax_swig_type_blackjax_swig_n_live_1000_n_delete_frac_0_5_num_inner_steps_per_dim_1_num_gibbs_sweeps_5_5_Hz_2048_Hz_Mc_1_219455_snr_30_inj_0013/runtime_seconds.txt

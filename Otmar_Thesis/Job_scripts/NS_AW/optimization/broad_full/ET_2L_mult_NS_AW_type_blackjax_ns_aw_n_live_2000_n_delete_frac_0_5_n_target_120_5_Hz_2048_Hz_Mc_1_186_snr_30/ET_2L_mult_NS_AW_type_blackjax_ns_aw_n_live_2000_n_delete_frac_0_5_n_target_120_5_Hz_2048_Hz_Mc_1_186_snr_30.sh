#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus=1
#SBATCH --partition=gpu_h100
#SBATCH --mem=30G
#SBATCH -t 05:00:00
#SBATCH --output=slurm-ET_2L_mult_NS_AW_type_blackjax_ns_aw_n_live_2000_n_delete_frac_0_5_n_target_120_5_Hz_2048_Hz_Mc_1_186_snr_30.out

# Silence the JAX cache warning
export PYTHONWARNINGS="ignore:Error writing persistent compilation cache entry:UserWarning"
 
source $HOME/Jim/.venv/bin/activate
cd $HOME/Jim/Otmar_Thesis/
 
start=$SECONDS
jim-run $HOME/Jim/Otmar_Thesis/Job_scripts/NS_AW/optimization/broad_full/ET_2L_mult_NS_AW_type_blackjax_ns_aw_n_live_2000_n_delete_frac_0_5_n_target_120_5_Hz_2048_Hz_Mc_1_186_snr_30/ET_2L_mult_NS_AW_type_blackjax_ns_aw_n_live_2000_n_delete_frac_0_5_n_target_120_5_Hz_2048_Hz_Mc_1_186_snr_30.toml
runtime=$((SECONDS - start))
echo "Python step took $runtime s"
mkdir -p /gpfs/home3/ovbenthem/DATA/new_prior_broad_full/NS_AW/optimization/ET_2L_mult_NS_AW_type_blackjax_ns_aw_n_live_2000_n_delete_frac_0_5_n_target_120_5_Hz_2048_Hz_Mc_1_186_snr_30
echo "$runtime" > /gpfs/home3/ovbenthem/DATA/new_prior_broad_full/NS_AW/optimization/ET_2L_mult_NS_AW_type_blackjax_ns_aw_n_live_2000_n_delete_frac_0_5_n_target_120_5_Hz_2048_Hz_Mc_1_186_snr_30/runtime_seconds.txt

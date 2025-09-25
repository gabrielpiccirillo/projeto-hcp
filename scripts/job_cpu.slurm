#SBATCH --job-name=dicom_processing_cpu       [cite: 169]
#SBATCH --output=results/%x_%j.out            [cite: 170]
#SBATCH --error=results/%x_%j.err             [cite: 171]
#SBATCH --time=00:10:00                       [cite: 172]
#SBATCH --ntasks=16                           [cite: 173]
#SBATCH --cpus-per-task=1                     [cite: 174]
#SBATCH --mem=4G                              [cite: 175]
#SBATCH --partition=cpu                       [cite: 176]

echo "Carregando módulos..."
module load python/3.10 mpi/openmpi # Exemplo, ajuste conforme o ambiente do SD [cite: 177]

echo "Iniciando em $(date)" [cite: 178]

srun python3 src/main.py [cite: 179]

echo "Finalizado em $(date)"
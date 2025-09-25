set -e

NP=4

echo "Executando o projeto localmente com ${NP} processos..."

mpirun -np ${NP} python3 src/main.py

echo "Execução local finalizada. Verifique a pasta /results."
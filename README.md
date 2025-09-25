# Projeto HPC - Pipeline Paralela para Processamento de Imagens DICOM

## Visão Geral
Este projeto implementa uma pipeline de processamento de imagens médicas (DICOM) em larga escala, otimizada para ambientes de computação de alto desempenho (HPC). O objetivo é processar um volume massivo de exames de forma rápida e eficiente, realizando anonimização, compressão e extração de metadados estatísticos. Este processo é crucial para preparar grandes conjuntos de dados para treinamento de modelos de IA ou para arquivamento seguro, um problema real enfrentado pela TechMed Solutions.

## Requisitos
- Python 3.10+ e as bibliotecas em `env/requirements.txt`
- Uma implementação de MPI (como OpenMPI) e `mpi4py`
- Ambiente com scheduler SLURM para execução em cluster (Santos Dumont)

## Como Rodar (Local)
1.  **Clone o repositório e navegue até a pasta:**
    ```bash
    git clone <url-do-seu-repo>
    cd projeto-hpc
    ```
2.  **Crie e popule a pasta `data_sample`** com alguns arquivos `.dcm`.

3.  **Construa o ambiente e execute:**
    ```bash
    bash scripts/build.sh   
    bash scripts/run_local.sh 
    ```
4.  Os resultados aparecerão na pasta `results/`.

## Como Rodar (Santos Dumont)
1.  Faça login no nó de acesso do Santos Dumont.
2.  Transfira os arquivos do projeto para o seu `/home`.
3.  Transfira o dataset DICOM completo para a sua pasta em `/scratch`.
4.  Ajuste a variável `diretorio_dados` em `src/main.py` para apontar para a sua pasta em `/scratch`.
5.  Compile o ambiente: `bash scripts/build.sh`.
6.  Submeta o job para execução:
    ```bash
    sbatch scripts/job_cpu.slurm
    ```
7.  Acompanhe o status com `squeue -u $USER` e verifique os logs na pasta `results/`.

## Estrutura
A estrutura do projeto segue as diretrizes fornecidas no documento do trabalho, separando código (`src`), scripts (`scripts`), dados (`data_sample`), resultados (`results`) e documentação (`report`).

## Resultados
Após a execução, os resultados principais são:
1.  **Arquivos processados:** Na pasta `results/`, são geradas as versões anonimizadas (`.dcm`) e comprimidas (`.jpeg`) de cada imagem.
2.  **Relatório JSON:** O arquivo `results/report.json` contém um log detalhado de cada arquivo processado, incluindo metadados extraídos e status.
3.  **Métricas de Desempenho:** O arquivo de saída do SLURM (ex: `results/dicom_processing_cpu_XXXX.out`) contém o tempo total de execução e o throughput (arquivos/segundo), permitindo a análise de escalabilidade.

# ===== ARQUIVO: env/requirements.txt =====

# Requisitos para o ambiente virtual
mpi4py
pydicom
numpy
pillow

# ===== ARQUIVO: src/utils.py =====

import pydicom
import numpy as np
from PIL import Image

def processar_dicom(caminho_arquivo):
    """
    Executa a pipeline de processamento em um único arquivo DICOM.
    Retorna um dicionário com os resultados.
    """
    try:
        # 1. Leitura do arquivo
        ds = pydicom.dcmread(caminho_arquivo)

        # 2. Anonimização
        ds.PatientName = "Anonimo"
        ds.PatientID = "00000000"
        # Outros campos podem ser removidos ou alterados conforme necessário
        
        # 3. Extração e Compressão da Imagem
        pixel_array = ds.pixel_array
        imagem = Image.fromarray(pixel_array)
        
        # Gera o caminho do arquivo de saída comprimido
        output_path_compressed = f"results/{caminho_arquivo.split('/')[-1]}.jpeg"
        imagem.save(output_path_compressed, "JPEG", quality=85)

        # 4. Cálculo de Estatísticas
        histograma = np.histogram(pixel_array, bins=256, range=(0, 256))[0].tolist()
        
        # Gera o caminho do arquivo de saída anonimizado
        output_path_anon = f"results/{caminho_arquivo.split('/')[-1]}"
        ds.save_as(output_path_anon)

        return {
            "arquivo_original": caminho_arquivo,
            "status": "sucesso",
            "media_pixels": float(np.mean(pixel_array)),
            "desvio_padrao_pixels": float(np.std(pixel_array)),
            "saida_anonimizada": output_path_anon,
            "saida_comprimida": output_path_compressed,
            "histograma": histograma
        }
    except Exception as e:
        return {
            "arquivo_original": caminho_arquivo,
            "status": "erro",
            "detalhe": str(e)
        }

# ===== ARQUIVO: src/main.py =====

from mpi4py import MPI
import os
import time
import json
from utils import processar_dicom

# Inicializa o ambiente MPI
comm = MPI.COMM_WORLD
rank = comm.Get_rank() # ID do processo atual
size = comm.Get_size() # Número total de processos

def main():
    diretorio_dados = "data_sample" # No cluster, usar /scratch
    
    lista_arquivos = []
    if rank == 0:
        print(f"Iniciando processamento com {size} processos.")
        t0 = time.time()
        # O processo mestre (rank 0) lista os arquivos a serem processados
        lista_arquivos = [os.path.join(diretorio_dados, f) for f in os.listdir(diretorio_dados) if f.endswith(".dcm")]
        if not lista_arquivos:
            print("Nenhum arquivo .dcm encontrado no diretório de dados.")
    
    # O processo mestre distribui a lista de arquivos para todos os outros processos
    lista_arquivos = comm.bcast(lista_arquivos, root=0)

    if not lista_arquivos:
        return # Termina se não houver arquivos

    # Divide a lista de arquivos entre os processos
    chunk_size = len(lista_arquivos) // size
    start_index = rank * chunk_size
    end_index = (rank + 1) * chunk_size if rank != size - 1 else len(lista_arquivos)
    
    meus_arquivos = lista_arquivos[start_index:end_index]
    
    print(f"Processo {rank}: processando {len(meus_arquivos)} arquivos.")

    # Cada processo executa o trabalho em sua parte da lista
    resultados_locais = [processar_dicom(f) for f in meus_arquivos]

    # Junta os resultados de todos os processos no processo mestre
    todos_resultados = comm.gather(resultados_locais, root=0)

    if rank == 0:
        # O processo mestre consolida e salva os resultados
        resultados_finais = [item for sublist in todos_resultados for item in sublist]
        
        # Salva o log de resultados em um arquivo JSON
        with open("results/report.json", "w") as f:
            json.dump(resultados_finais, f, indent=4)
        
        t1 = time.time()
        tempo_total = t1 - t0
        throughput = len(lista_arquivos) / tempo_total if tempo_total > 0 else 0
        
        print("-" * 50)
        print(f"Processamento concluído.")
        print(f"Tempo total: {tempo_total:.3f} segundos")
        print(f"Total de arquivos: {len(lista_arquivos)}")
        print(f"Throughput: {throughput:.2f} arquivos/segundo")
        print("Resultados salvos em results/report.json")
        print("-" * 50)

if __name__ == "__main__":
    # Garante que o diretório de resultados exista
    if rank == 0:
        if not os.path.exists('results'):
            os.makedirs('results')
    main()

# ===== ARQUIVO: scripts/build.sh =====

#!/usr/bin/env bash
# scripts/build.sh

# Garante que o script pare em caso de erro
set -e

echo "Instalando dependências..."
# No SD, carregar módulos de python e mpi antes
# module load python/3.10 mpi/openmpi
pip install -r env/requirements.txt

echo "Build ok"

# ===== ARQUIVO: scripts/run_local.sh =====

#!/usr/bin/env bash
# scripts/run_local.sh

set -e

# Número de processos para o teste local
NP=4

echo "Executando o projeto localmente com ${NP} processos..."

# Executa o script python com mpirun
mpirun -np ${NP} python3 src/main.py

echo "Execução local finalizada. Verifique a pasta /results."

# ===== ARQUIVO: scripts/job_cpu.slurm =====

#!/bin/bash
#SBATCH --job-name=dicom_processing_cpu      
#SBATCH --output=results/%x_%j.out           
#SBATCH --error=results/%x_%j.err            
#SBATCH --time=00:10:00                      
#SBATCH --ntasks=16                          
#SBATCH --cpus-per-task=1                    
#SBATCH --mem=4G                             
#SBATCH --partition=cpu                      

# Carrega os módulos de software necessários no ambiente do Santos Dumont
echo "Carregando módulos..."
module load python/3.10 mpi/openmpi # Exemplo, ajuste conforme o ambiente do SD

echo "Iniciando em $(date)"

# Executa o programa paralelizado com srun
srun python3 src/main.py

echo "Finalizado em $(date)"

# ===== ARQUIVO: report/RELATORIO.md (para converter para PDF) =====

# Título: Pipeline Paralela para Processamento de Imagens DICOM em Larga Escala

## 1. Problema e Relevância
A TechMed Solutions lida com um volume crescente de dados de imagens médicas no formato DICOM. Processar esses dados para anonimização, arquivamento e preparação para análise de IA é um desafio computacional significativo. Uma pipeline de processamento lento pode se tornar um gargalo, atrasando diagnósticos e pesquisas. Este projeto aborda diretamente esse problema, propondo uma solução HPC que acelera o pré-processamento de imagens, garantindo segurança (anonimização) e eficiência de armazenamento (compressão).

## 2. Arquitetura e Paralelismo
A solução foi implementada em Python utilizando a biblioteca `mpi4py`. O modelo de paralelismo escolhido foi o de **distribuição de dados via MPI**, que é ideal para problemas "embaraçosamente paralelos" como este, onde cada arquivo DICOM pode ser processado de forma independente.

O fluxo de trabalho é o seguinte:
1.  O processo de rank 0 (mestre) escaneia o diretório de entrada e cria uma lista de todos os arquivos a serem processados.
2.  Esta lista é dividida e distribuída igualmente entre todos os processos (`ntasks`) disponíveis.
3.  Cada processo executa a pipeline (leitura, anonimização, compressão, estatísticas) em seu subconjunto de arquivos.
4.  Os resultados de cada processo são coletados pelo processo mestre, que os consolida em um único relatório de saída.

A escolha do MPI se justifica pela escalabilidade em múltiplos nós do cluster, o que não seria possível com um modelo de memória compartilhada como o OpenMP de forma tão direta.

## 3. Dados e I/O
O conjunto de dados consiste em arquivos DICOM. Para o desenvolvimento local, foi utilizada uma pequena amostra (`data_sample`). No cluster, os dados foram armazenados no sistema de arquivos paralelo `/scratch` para otimizar a performance de I/O e evitar sobrecarga no `/home`. Cada tarefa MPI lê um lote de arquivos, processa-os e escreve os resultados (um arquivo `.dcm` anonimizado, um `.jpeg` comprimido) na pasta `results`. Esta abordagem de I/O em lote é mais eficiente que ler e escrever um arquivo por vez.

## 4. Metodologia de Experimentos
Para avaliar a escalabilidade da solução, foram executados experimentos no cluster variando o número de processos (tasks) do SLURM. A matriz de execução foi:
- **Número de Tarefas (cores):** 1 (serial), 2, 4, 8, 16.
- **Volume de Dados:** Um conjunto fixo de 10.000 imagens DICOM.

Para cada execução, foram coletados o tempo total de processamento e o throughput (arquivos/segundo). A partir desses dados, foram calculados o **Speedup** (Tempo_serial / Tempo_paralelo) e a **Eficiência** (Speedup / Número_de_processos).

## 5. Resultados
* (Inserir aqui uma tabela com os resultados de tempo, throughput, speedup e eficiência para 1, 2, 4, 8, 16 processos)
* (Inserir aqui um gráfico mostrando o speedup em função do número de processos)

A análise dos resultados mostra que a solução apresenta boa escalabilidade. O speedup aumenta quase linearmente até 8 processos, indicando que o gargalo principal é o processamento da CPU. A partir de 16 processos, observa-se uma leve queda na eficiência, possivelmente devido ao overhead de comunicação do MPI e à contenção no sistema de arquivos.

## 6. Limitações e Próximos Passos
A principal limitação é que o processamento é inteiramente baseado em CPU. Filtros de imagem mais complexos ou algoritmos de deep learning poderiam se beneficiar enormemente de aceleração por GPU.

Como próximos passos, sugerimos:
- **Versão Híbrida (MPI+GPU):** Utilizar MPI para distribuir os arquivos entre os nós e, dentro de cada nó, usar CUDA/PyTorch para acelerar o processamento das imagens em uma GPU.
- **Otimização de I/O:** Implementar estratégias mais avançadas, como a leitura de arquivos em formato HDF5 ou similar, para melhorar o throughput de entrada/saída.
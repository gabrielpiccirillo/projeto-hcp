# src/main.py
from mpi4py import MPI
import os
import time
import json
from utils import processar_dicom

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

def main():
    diretorio_dados = "data_sample"
    
    lista_arquivos = []
    if rank == 0:
        print(f"Iniciando processamento com {size} processos.")
        t0 = time.time()
        lista_arquivos = [os.path.join(diretorio_dados, f) for f in os.listdir(diretorio_dados) if f.endswith(".dcm")]
        if not lista_arquivos:
            print("Nenhum arquivo .dcm encontrado no diretório de dados.")
    
    lista_arquivos = comm.bcast(lista_arquivos, root=0)

    if not lista_arquivos:
        return

    chunk_size = len(lista_arquivos) // size
    start_index = rank * chunk_size
    end_index = (rank + 1) * chunk_size if rank != size - 1 else len(lista_arquivos)
    
    meus_arquivos = lista_arquivos[start_index:end_index]
    
    print(f"Processo {rank}: processando {len(meus_arquivos)} arquivos.")

    resultados_locais = [processar_dicom(f) for f in meus_arquivos]

    todos_resultados = comm.gather(resultados_locais, root=0)

    if rank == 0:
        resultados_finais = [item for sublist in todos_resultados for item in sublist]
        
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
    if rank == 0:
        if not os.path.exists('results'):
            os.makedirs('results')
    main()
import pydicom
import numpy as np
from PIL import Image

def processar_dicom(caminho_arquivo):

    try:
        ds = pydicom.dcmread(caminho_arquivo)

        ds.PatientName = "Anonimo"
        ds.PatientID = "00000000"
        
        pixel_array = ds.pixel_array
        imagem = Image.fromarray(pixel_array)
        
        output_path_compressed = f"results/{caminho_arquivo.split('/')[-1]}.jpeg"
        imagem.save(output_path_compressed, "JPEG", quality=85)

        histograma = np.histogram(pixel_array, bins=256, range=(0, 256))[0].tolist()
        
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
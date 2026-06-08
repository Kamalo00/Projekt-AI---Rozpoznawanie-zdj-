import os
import ollama
from PIL import Image, ImageEnhance

def preprocess_image(image_path):
    img = Image.open(image_path)
    enhancer = ImageEnhance.Sharpness(img)
    img_enhanced = enhancer.enhance(1.5)
    
#Zapis w folderze tymczasowym
    temp_path = "./temp_process.jpg"
    img_enhanced.save(temp_path)
    return temp_path

#Zdefinowany prompt
universal_prompt = (
   "You are an advanced object, image detection and recognition system.\n"
   "Analyze the image step-by-step to achieve maximum precision. \n\n"
   "Output EXACTLY this format:\n"
   "- Main Category: [e.g., Electronics, Animal, Vehicle, Household item, Building, Monument]\n"
   "- Brand/Creator: [Brand name, if visible. If none, write 'Generic']\n"
   "- Exact Model/Type: [Specific model code, species of animal, or exact name]\n"
   "- Dominant Colors: [List 1-3 main colors]\n"
   "- Visible Text: [Read any text, plates or labels. If none, write 'None']\n"
   "- Context/Setting: [Describe the environment, or write 'Studio shot / Plain background']"
)

#Folder do analizy znajdujacych się w nim zdjęć
folder_path = '.' 
output_file_path = './wyniki_analizy.txt'

print("Rozpoczynam analizę folderu...")

with open(output_file_path, 'w', encoding='utf-8') as f_out:

    for file_name in os.listdir(folder_path):
        if file_name.lower().endswith(('.png', '.jpg', '.jpeg')) and file_name != 'temp_process.jpg':
            
            full_image_path = os.path.join(folder_path, file_name)
            print(f"Analizuję plik: {file_name}...")
            
            try:
                processed_img_path = preprocess_image(full_image_path)
    
                res = ollama.chat(
                    model='llama3.2-vision',
                    messages=[
                        {
                            'role': 'system',
                            'content': "You are an automated image-to-text metadata extractor. Your job is to return structural data based strictly on visual inputs."            
                        },
                        {
                            'role': 'user',
                            'content': universal_prompt,
                            'images': [processed_img_path]
                        }
                    ],
                    options={
                        'temperature': 0.0,  
                        'top_p': 0.1        
                    }
                )
                
                ai_result = res['message']['content']
        
                f_out.write(f"========================================\n")
                f_out.write(f"NAZWA PLIKU: {file_name}\n")
                f_out.write(f"========================================\n")
                f_out.write(f"{ai_result}\n\n")
                
            except Exception as e:
                print(f"Błąd podczas analizy pliku {file_name}: {e}")

# Usuwanie pliku tymczasowego
if os.path.exists("./temp_process.jpg"):
    os.remove("./temp_process.jpg")

print(f"Gotowe! Wszystkie wyniki zostały zapisane w: {output_file_path}")
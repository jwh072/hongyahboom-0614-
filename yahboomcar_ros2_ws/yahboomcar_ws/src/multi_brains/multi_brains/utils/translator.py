
import yaml
import os

class LogTranslator:
    def __init__(self, language='zh'):
        
        self.language = language
        self.translations = {}
    def load_translations_file(self,language_dir:str)->bool:
        lang_file = os.path.join(language_dir, f"{self.language}.yaml")
        try:
            with open(lang_file, 'r', encoding='utf-8') as f:
                self.translations = yaml.safe_load(f)
            return True
        except :
            return False
    
    def get_text(self, key:str, **kwargs)->str:
        text = self.translations.get(key)
        try:
            return text.format(**kwargs)
        except KeyError:
            print("The translation key cannot be found. Please check if the language configuration file has been accidentally modified")
            return text
from utils.pretraitement_text import tokenize_text
import re
import spacy
nlp = spacy.load("en_core_web_sm")



def get_pos_path(pos_tags, position, path_length=3):
    """Extrait un chemin POS autour d'une position"""
    start = max(0, position - path_length)
    end = min(len(pos_tags), position + path_length + 1)
    path_tags = [pos for word, pos in pos_tags[start:end]]
    return " ".join(path_tags) if path_tags else "UNK"

def find_rel_position(sentence, clue_words):
    """Trouve la position du premier mot de relation"""
    if not clue_words:
        return None
    
    tokens = tokenize_text(sentence.lower())
    for clue in clue_words:
        if clue in tokens:
            return tokens.index(clue)
    return None

def count_entity_occurrences(sentence, entity_type, doc):
    """Compte les entités d'un type dans la phrase"""
    count = 0
    for passage in doc['passages']:
        for annotation in passage['annotations']:
            if (annotation['type'] == entity_type and 
                annotation['text'].lower() in sentence.lower()):
                count += 1
    return count

def check_entity_in_title(doc, entity):
    """Vérifie si une entité est dans le titre"""
    for passage in doc['passages']:
        if passage['type'] == 'title':
            if entity['text'].lower() in passage['text'].lower():
                return 1
    return 0

def extract_direction_words(sentence, entity_text, window=3):
    doc = nlp(sentence)
    entity_tokens = entity_text.lower().split()
    
    # Chercher la position de l'entité dans la phrase
    for i in range(len(doc) - len(entity_tokens) + 1):
        if [tok.text.lower() for tok in doc[i:i+len(entity_tokens)]] == entity_tokens:
            start = max(0, i - window)
            end = min(len(doc), i + len(entity_tokens) + window)
            context_tokens = doc[start:end]
            
            # Extraire les mots “directionnels” : verbes et adjectifs autour
            direction_words = [tok.lemma_ for tok in context_tokens if tok.pos_ in {"VERB", "AUX", "ADJ"}]
            return direction_words
    return []

def check_direction_around(sentence, entity_text):
    """Vérifie la présence de mots de direction autour de l'entité"""
    direction_words = extract_direction_words(sentence, entity_text)
    tokens = tokenize_text(sentence.lower())
    entity_tokens = tokenize_text(entity_text.lower())
    
    # Trouver la position de l'entité
    for i in range(len(tokens) - len(entity_tokens) + 1):
        if tokens[i:i+len(entity_tokens)] == entity_tokens:
            # Vérifier les mots autour
            start = max(0, i - 3)
            end = min(len(tokens), i + len(entity_tokens) + 3)
            context = tokens[start:end]
            return 1 if any(word in context for word in direction_words) else 0
    return 0

def check_words_around(sentence, entity_text, target_words):
    """Vérifie la présence de mots cibles autour de l'entité"""
    tokens = tokenize_text(sentence.lower())
    entity_tokens = tokenize_text(entity_text.lower())
    
    for i in range(len(tokens) - len(entity_tokens) + 1):
        if tokens[i:i+len(entity_tokens)] == entity_tokens:
            start = max(0, i - 3)
            end = min(len(tokens), i + len(entity_tokens) + 3)
            context = tokens[start:end]
            return 1 if any(word in context for word in target_words) else 0
    return 0

def check_dose_near_entity(sentence, entity_text, dose_patterns):
    """Vérifie la présence de doses près de l'entité"""
    # Chercher dans une fenêtre de 50 caractères autour de l'entité
    entity_lower = entity_text.lower()
    sentence_lower = sentence.lower()
    
    entity_pos = sentence_lower.find(entity_lower)
    if entity_pos == -1:
        return 0
    
    start = max(0, entity_pos - 50)
    end = min(len(sentence), entity_pos + len(entity_text) + 50)
    context = sentence[start:end]
    
    return 1 if any(re.search(pattern, context) for pattern in dose_patterns) else 0
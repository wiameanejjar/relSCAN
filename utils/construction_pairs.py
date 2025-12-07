import re
import spacy
from utils.pretraitement_text import tokenize_text



nlp = spacy.load("en_core_web_sm")


def normalize_text(text):
    return re.sub(r"[-_]", " ", text.lower())

def extract_clue_words(sentence, chemical, disease):
    """
    Extrait les clue words entre une entité chimique et une entité maladie dans une phrase.
    """
    if sentence is None:
        return ""
    doc = nlp(sentence)

    chemical_lower = chemical.lower()
    disease_lower = disease.lower()

    # Identifier les tokens correspondant aux entités
    chem_tokens = [tok for tok in doc if tok.text.lower() in chemical_lower.split()]
    dis_tokens = [tok for tok in doc if tok.text.lower() in disease_lower.split()]

    if not chem_tokens or not dis_tokens:
        return []

    chem_head = chem_tokens[-1]
    dis_head = dis_tokens[0]
    dis_span = set(dis_tokens)  # On exclut uniquement les tokens de disease

    # Chemin vers la racine pour chaque entité
    def path_to_root(tok):
        path = []
        while tok is not None:
            path.append(tok)
            tok = tok.head if tok != tok.head else None
        return path

    chem_path = path_to_root(chem_head)
    dis_path = path_to_root(dis_head)

    # Trouver le premier ancêtre commun
    common = set(chem_path) & set(dis_path)
    if not common:
        return []

    lca = next(tok for tok in chem_path if tok in common)
    path = chem_path[:chem_path.index(lca)+1] + list(reversed(dis_path[:dis_path.index(lca)]))

    # Définir les types de dépendances et POS à garder
    deps_ok = {"acl", "advcl", "ROOT", "conj", "attr", "nsubj", "dobj"}
    pos_ok = {"VERB", "AUX", "ADJ", "NOUN"}

    clue_words = []
    for tok in path:
        if (tok.dep_ in deps_ok or tok.pos_ in pos_ok) and tok not in dis_span:
            # gérer les tirets comme mots séparés
            lemmas = tok.lemma_.replace("-", " ").lower().split()
            for lemma in lemmas:
                if lemma and lemma not in clue_words:
                    clue_words.append(lemma)

    return " ".join(clue_words)

def find_entity_position(sentence, entity_text):
    """Trouve la position d'une entité dans la phrase tokenisée"""
    if not sentence or not entity_text:
        return None
    
    try:
        # Tokeniser la phrase
        tokens = tokenize_text(sentence)
        # Tokeniser l'entité (peut contenir plusieurs mots)
        entity_tokens = tokenize_text(entity_text)
        
        # Chercher la séquence de tokens correspondant à l'entité
        for i in range(len(tokens) - len(entity_tokens) + 1):
            # Vérifier si la séquence correspond (insensible à la casse)
            if (tokens[i:i+len(entity_tokens)] == entity_tokens or
                [t.lower() for t in tokens[i:i+len(entity_tokens)]] == [e.lower() for e in entity_tokens]):
                return i  # Retourne la position de début
        
        # Si pas trouvé exactement, chercher une correspondance partielle
        for i, token in enumerate(tokens):
            if entity_text.lower() in token.lower():
                return i
                
        return None
        
    except Exception as e:
        print(f"Erreur dans find_entity_position: {e}")
        return None
    
def get_gold_label(entity1, entity2, doc):
    """Détermine le label gold basé sur les relations CID du document"""
    # Vérifier d'abord si c'est une paire Chemical-Disease
    if not ((entity1['type'] == 'Chemical' and entity2['type'] == 'Disease') or
            (entity2['type'] == 'Chemical' and entity1['type'] == 'Disease')):
        return 0  # Pas une paire Chemical-Disease
    
    # Identifier les IDs
    entity1_id = entity1['id']
    entity2_id = entity2['id']
    
    # Vérifier si cette paire est dans les relations CID du document
    for rel_chem_id, rel_dis_id in doc.get('relations', []):
        if ((entity1_id == rel_chem_id and entity2_id == rel_dis_id) or
            (entity2_id == rel_chem_id and entity1_id == rel_dis_id)):
            return 1  # Relation CID trouvée
    
    return 0  # Pas de relation CID

def check_co_occurrence(sentence, entity1_text, entity2_text):
    """Vérifie si deux entités co-occurrent dans une même phrase"""
    if not sentence or not entity1_text or not entity2_text:
        return False
    
    sentence_lower = sentence.lower()
    entity1_lower = entity1_text.lower()
    entity2_lower = entity2_text.lower()
    
    # Gérer les tirets remplacés par underscores
    entity1_lower_alt = entity1_lower.replace('-', '_')
    entity2_lower_alt = entity2_lower.replace('-', '_')
    
    return ((entity1_lower in sentence_lower or entity1_lower_alt in sentence_lower) and
            (entity2_lower in sentence_lower or entity2_lower_alt in sentence_lower))
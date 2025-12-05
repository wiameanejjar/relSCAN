import nltk


def tokenize_text(text):
        return nltk.word_tokenize(text)
    
def sentence_segmentation(text):
    return nltk.sent_tokenize(text)

def manage_entities_with_dash(text, annotations):
    new_text = text
    offsets_to_replace = []

    # On ne remplace que dans les entités Chemical et Disease
    for ann in annotations:
        span = ann["text"]
        span_replaced = span.replace("-", "_")

        if "-" in span:
            new_text = new_text.replace(span, span_replaced)

    return new_text


def simplify_sentence(sentence, entities):
        """Simplification des phrases pour focus sur les entités"""
        # Garder seulement les entités et leur contexte immédiat
        words = tokenize_text(sentence)
        simplified = []
        
        for word in words:
            # Vérifier si le mot fait partie d'une entité
            is_entity = any(entity['text'].lower() in word.lower() for entity in entities)
            if is_entity or len(word) > 3:  # Garder les mots significatifs
                simplified.append(word)
        
        return ' '.join(simplified)
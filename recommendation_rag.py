import json
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np
import os

RAG_INDEX_PATH = "media_rag.index"
RAG_DATA_PATH = "media_rag_data.json"

class MediaRecommender:
    def __init__(self):
        # We use a small, fast model for embeddings
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.index = None
        self.media_items = []
        self._initialize_data()

    def _initialize_data(self):
        # Sample structured data
        self.media_items = [
            # MUSIC
            {"category": "music", "title": "Weightless by Marconi Union", "description": "Clinically proven to reduce stress and anxiety significantly.", "emotion_target": ["stress", "anxiety", "fear"]},
            {"category": "music", "title": "Lo-Fi Beats to Relax/Study To", "description": "Chill, repetitive beats that help you focus and calm nerves.", "emotion_target": ["stress", "nervousness"]},
            {"category": "music", "title": "Upbeat Indie Pop", "description": "High energy music to boost your mood when you are feeling down.", "emotion_target": ["sadness", "grief"]},
            {"category": "music", "title": "Classical Piano (Chopin/Debussy)", "description": "Soothing melodies to relax the mind.", "emotion_target": ["annoyance", "disapproval", "stress"]},
            # GAMES
            {"category": "games", "title": "Stardew Valley", "description": "A relaxing farming simulator where you build a life at your own pace. Great for de-stressing.", "emotion_target": ["stress", "anxiety", "sadness"]},
            {"category": "games", "title": "Animal Crossing", "description": "A peaceful life simulator with cute animals and no pressure.", "emotion_target": ["stress", "sadness", "fear"]},
            {"category": "games", "title": "Doom Eternal", "description": "Fast-paced action to safely let out frustration and anger.", "emotion_target": ["anger", "annoyance", "disgust"]},
            {"category": "games", "title": "Journey", "description": "A beautiful, contemplative exploration game to find peace.", "emotion_target": ["grief", "sadness"]},
            # BOOKS
            {"category": "books", "title": "The Boy, the Mole, the Fox and the Horse", "description": "A beautiful, comforting book full of gentle wisdom and drawings.", "emotion_target": ["sadness", "grief", "stress"]},
            {"category": "books", "title": "The Power of Now by Eckhart Tolle", "description": "A guide to spiritual enlightenment and living in the present moment to reduce anxiety.", "emotion_target": ["anxiety", "fear", "nervousness"]},
            {"category": "books", "title": "Good Omens", "description": "A hilarious fantasy comedy to lift your spirits and make you laugh.", "emotion_target": ["sadness", "annoyance"]},
            {"category": "books", "title": "Meditations by Marcus Aurelius", "description": "Stoic philosophy to help you find inner calm regardless of external circumstances.", "emotion_target": ["anger", "disapproval", "stress"]}
        ]

        if os.path.exists(RAG_INDEX_PATH) and os.path.exists(RAG_DATA_PATH):
            self.index = faiss.read_index(RAG_INDEX_PATH)
            with open(RAG_DATA_PATH, 'r') as f:
                self.media_items = json.load(f)
        else:
            self._build_index()

    def _build_index(self):
        print("Building RAG Index for Media Recommendations...")
        texts_to_embed = []
        for item in self.media_items:
            # We construct a rich document string for embedding
            text = f"Category: {item['category']}. Emotion targets: {', '.join(item['emotion_target'])}. Title: {item['title']}. Description: {item['description']}"
            texts_to_embed.append(text)
        
        embeddings = self.model.encode(texts_to_embed, convert_to_numpy=True)
        dimension = embeddings.shape[1]
        
        # L2 distance index
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)
        
        # Save to disk
        faiss.write_index(self.index, RAG_INDEX_PATH)
        with open(RAG_DATA_PATH, 'w') as f:
            json.dump(self.media_items, f)
        print("RAG Index Built")

    def recommend(self, category, emotion_state):
        # Query format: "I am feeling [emotions], recommend me some [category] to help me."
        query = f"I am feeling {emotion_state}. Recommend me some {category} to help me."
        
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        
        # Search for top 5 matches
        k = 5
        distances, indices = self.index.search(query_embedding, k)
        
        results = []
        for idx in indices[0]:
            if idx != -1:
                item = self.media_items[idx]
                # Filter by category explicitly since vector search might return other categories if text is similar
                if item['category'] == category.lower():
                    results.append(item)
                    if len(results) >= 2: # Return top 2 matching category
                        break
                        
        return results

# Singleton instance
recommender = MediaRecommender()

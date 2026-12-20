# llm_server_stress.py - Stress test du serveur LLM OpenAI-compatible
# Vérifie la stabilité du serveur sous charge variable et la récupération après erreurs
# Utilisation: python bench/llm_server_stress.py [port] [duration_seconds]
import asyncio
import httpx
import json
import time
import sys
from typing import List, Dict, Any

async def test_stress(port: int, duration: int = 60):
    """Test de stress du serveur LLM avec charge variable"""
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    
    prompts = [
        "Once upon a time, there was a little girl named Lily.",
        "The sun was setting over the mountains.",
        "A robot walked through the forest.",
        "In the year 2150, humans and AI coexisted.",
        "Once, a dragon guarded a golden treasure."
    ]
    
    results = []
    errors = []
    start_time = time.time()
    
    async with httpx.AsyncClient(timeout=60.0) as client:
        while time.time() - start_time < duration:
            # Charge variable: 1-5 requêtes simultanées
            batch_size = (int(time.time()) % 5) + 1
            
            tasks = []
            for i in range(batch_size):
                prompt = prompts[i % len(prompts)]
                tasks.append(
                    client.post(
                        url,
                        json={
                            "model": "tinystories-15m",
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": 100,
                            "temperature": 0.7
                        }
                    )
                )
            
            responses = await asyncio.gather(*tasks, return_exceptions=True)
            
            for i, resp in enumerate(responses):
                if isinstance(resp, Exception):
                    errors.append(f"Request {i}: {type(resp).__name__}: {resp}")
                elif resp.status_code != 200:
                    errors.append(f"Request {i}: HTTP {resp.status_code}")
                else:
                    data = resp.json()
                    if "choices" in data and len(data["choices"]) > 0:
                        content = data["choices"][0]["message"]["content"]
                        results.append({
                            "prompt": prompts[i % len(prompts)],
                            "response": content,
                            "timestamp": time.time(),
                            "status": "success"
                        })
                    else:
                        errors.append(f"Request {i}: Invalid response structure")
            
            await asyncio.sleep(0.5)
    
    return results, errors

def analyze_results(results: List[Dict], errors: List[str]):
    """Analyse des résultats du stress test"""
    total_requests = len(results) + len(errors)
    success_rate = (len(results) / total_requests * 100) if total_requests > 0 else 0
    
    print(f"\n=== Analyse du stress test ===")
    print(f"Requêtes totales: {total_requests}")
    print(f"Réussies: {len(results)}")
    print(f"Échecs: {len(errors)}")
    print(f"Taux de réussite: {success_rate:.2f}%")
    
    if errors:
        print(f"\n=== Erreurs rencontrées ===")
        for err in errors[:10]:  # Limiter à 10 premières erreurs
            print(f"  - {err}")
        if len(errors) > 10:
            print(f"  ... et {len(errors) - 10} autres")
    
    if results:
        print(f"\n=== Échantillons de réponses ===")
        for i, res in enumerate(results[:5]):  # Limiter à 5 échantillons
            prompt_preview = res["prompt"][:50] + "..." if len(res["prompt"]) > 50 else res["prompt"]
            response_preview = res["response"][:100] + "..." if len(res["response"]) > 100 else res["response"]
            print(f"  {i+1}. Prompt: {prompt_preview}")
            print(f"     Réponse: {response_preview}")
    
    return success_rate > 90  # Critère de réussite

async def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8462
    duration = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    
    print(f"Démarrage du stress test du serveur LLM sur le port {port}")
    print(f"Durée: {duration} secondes")
    print("-" * 50)
    
    results, errors = await test_stress(port, duration)
    success = analyze_results(results, errors)
    
    if success:
        print("\n✅ Stress test réussi!")
        sys.exit(0)
    else:
        print("\n❌ Stress test échoué!")
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())

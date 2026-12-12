from pathlib import Path
from huggingface_hub import snapshot_download

datasets = [
    ("Booking-com/accommodation-reviews", Path("./data/raw/booking_reviews_data")),
    ("argilla/tripadvisor-hotel-reviews", Path("./data/raw/tripadvisor_hotel_reviews_data")),
    ("crawlfeeds/Booking-Hotel-Reviews-Dataset", Path("./data/raw/crawlfeeds_booking_reviews_data")),
]


def ja_descarregado(pasta: Path) -> bool:
    if not pasta.exists() or not pasta.is_dir():
        return False
    # Ignora a pasta oculta de cache do Hugging Face e verifica se existem ficheiros
    ficheiros = [
        p for p in pasta.rglob("*")
        if p.is_file() and ".cache" not in p.parts
    ]
    return len(ficheiros) > 0


for repo_id, local_dir in datasets:
    if ja_descarregado(local_dir):
        print(f"Já descarregado, a saltar: {local_dir}")
        local_path = str(local_dir)
    else:
        local_path = snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(local_dir),
        )
        print("Guardado em:", local_path)
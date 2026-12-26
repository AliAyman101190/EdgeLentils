# Download 4 scenes from HPatches (Balntas et al., CVPR 2017), used for sign matching
# Run from the project folder: python road_scene/download_signs.py
# Each scene has 6 photos (1.ppm to 6.ppm) and the true homography
# from photo 1 to each other photo (H_1_2 to H_1_6)
import io
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/hpatches-sequences-release.zip"
SCENES = ["coffeehouse", "posters", "strand", "graffiti"]
OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "signs"


# Read parts of a file on the internet as if it were on this computer
# The full zip is 1.28 GB, and this way we download only the scenes we need
class RemoteFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.position = url, 0
        # Ask for one byte, because the answer also gives the size of the whole file
        self.size = int(self.request(0, 0).headers["Content-Range"].split("/")[1])

    def request(self, first, last):
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={first}-{last}"})
        response = urllib.request.urlopen(request, timeout=60)
        if response.status != 206:
            raise OSError("The server did not send only the requested part")
        return response

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        start = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = start + offset
        return self.position

    def readinto(self, buffer):
        if self.position >= self.size:
            return 0
        last = min(self.position + len(buffer), self.size) - 1
        data = self.request(self.position, last).read()
        buffer[:len(data)] = data
        self.position += len(data)
        return len(data)


# Download one scene, skipping files that are already saved
def download_scene(scene):
    folder = OUT / scene
    folder.mkdir(parents=True, exist_ok=True)
    archive = zipfile.ZipFile(io.BufferedReader(RemoteFile(URL), 1 << 20))
    for item in archive.infolist():
        parts = item.filename.split("/")
        if item.is_dir() or "__MACOSX" in parts or parts[-2] != f"v_{scene}":
            continue
        path = folder / parts[-1]
        if not path.exists() or path.stat().st_size != item.file_size:
            # The zip checks that every file arrived without errors
            path.write_bytes(archive.read(item))
    return scene, len(list(folder.glob("*.ppm"))), len(list(folder.glob("H_1_*")))


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        for scene, photos, homographies in pool.map(download_scene, SCENES):
            print(f"{scene}: {photos} photos, {homographies} homographies", flush=True)
    print("Saved in", OUT)

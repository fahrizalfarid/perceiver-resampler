# Perceiver Resampler (versi sederhana)

Folder ini berisi contoh implementasi kecil **Perceiver Resampler** (gaya Flamingo) menggunakan PyTorch.

Intinya: modul ini mengubah fitur dengan jumlah token yang panjang/bervariasi menjadi **jumlah token yang tetap** (`num_latents`). Ini berguna di model multimodal (misalnya gambar → teks), karena fitur visual biasanya panjang, lalu ingin "diringkas" jadi beberapa token saja sebelum masuk ke model bahasa.

## Isi folder

- `perceiver_block.py` — blok dasar Perceiver (1 layer).
- `independent_perceiver_resampler.py` — resampler untuk **1** sumber fitur.
- `shared_perceiver_resampler.py` — resampler untuk **2** sumber fitur yang diproses bersama.
- `__init__.py` — file kosong (penanda package).

## Cara kerja singkat

Bayangkan `hidden_states` adalah banyak token fitur (misalnya hasil encoder gambar), dan `latents` adalah sekumpulan token "ringkasan" yang jumlahnya tetap.

1. Siapkan latent learnable (bisa dilatih) berukuran `[num_latents, d_model]`.
2. Latent membaca informasi dari fitur lewat **cross-attention**.
3. Latent saling bertukar informasi lewat **self-attention**.
4. Latent diproses oleh **FFN** (feed-forward network).
5. Langkah 2–4 bisa diulang beberapa layer (`n_layers`).
6. Hasil akhir dinormalisasi (`LayerNorm`) lalu dikembalikan.

Karena yang dikembalikan adalah latent, outputnya selalu berukuran tetap: `[batch_size, num_latents, d_model]`, tidak peduli panjang input (`T`) berapa.

## 1) `PerceiverBlock`

File: `perceiver_block.py`

Satu blok melakukan 3 tahap (semuanya pakai *residual connection* / ditambah kembali ke inputnya):

1. **Cross-attention (latent ← hidden_states)**
   - Query (`q`) berasal dari `latents` (setelah `LayerNorm`).
   - Key/Value (`kv`) berasal dari `hidden_states` (setelah `LayerNorm`).
   - Hasil attention ditambahkan ke `latents`.
   - Makna: latent "mengambil" informasi penting dari fitur input.

2. **Self-attention (antar latent)**
   - `latents` di-`LayerNorm`, lalu self-attention (`q=k=v=latents`).
   - Hasilnya ditambahkan ke `latents`.
   - Makna: tiap latent bisa saling berbagi informasi.

3. **FFN**
   - `Linear(d_model -> 4*d_model) -> GELU -> Linear(4*d_model -> d_model) -> Dropout`
   - Hasilnya ditambahkan ke `latents`.

Bentuk tensor (menggunakan `batch_first=True`):
- `latents`: `[B, N_latent, D]`
- `hidden_states`: `[B, T, D]`
- output: `[B, N_latent, D]`

> Catatan: di kode ada `self.norm_ffn = LayerNorm(d_model)`, tetapi belum dipakai di `forward`.

## 2) `IndependentPerceiverResampler`

File: `independent_perceiver_resampler.py`

Dipakai ketika hanya ada **satu** input fitur (`hidden_states`).

Yang dibuat di `__init__`:
- `self.latents`: parameter learnable berukuran `[num_latents, d_model]`, diinisialisasi kecil (`randn * 0.02`) supaya training awal lebih stabil.
- `self.blocks`: daftar `PerceiverBlock` sebanyak `n_layers`.
- `self.final_norm`: `LayerNorm` akhir.

Alur `forward(hidden_states)`:
1. Ambil `batch_size`, lalu broadcast latent menjadi `[B, num_latents, d_model]`.
2. Untuk setiap block: `latents = block(latents, hidden_states)`.
3. Kembalikan `self.final_norm(latents)`.

Contoh di bagian bawah file:
- Input: `hidden_states` ukuran `[1, 512, 1024]` (`B=1, T=512, D=1024`)
- Output: `[1, 64, 1024]` (`T` berubah dari 512 menjadi 64)

## 3) `SharedPerceiverResampler`

File: `shared_perceiver_resampler.py`

Dipakai ketika ada **dua** input fitur (`hidden_states_1` dan `hidden_states_2`) yang ingin diproses bersama dengan latent/blok yang sama.

Tambahan penting:
- `hidden_states_1_type` dan `hidden_states_2_type`: embedding tipe learnable berukuran `[1, 1, d_model]`.
- Embedding ini ditambahkan ke masing-masing input supaya model tahu token itu berasal dari stream mana.

Alur `forward(hidden_states_1, hidden_states_2)`:
1. Broadcast latent ke ukuran batch: `[B, num_latents, d_model]`.
2. Tambahkan type embedding ke tiap stream.
3. Gabungkan kedua stream di sumbu sequence: `torch.cat([hidden_states_1, hidden_states_2], dim=1)` sehingga jadi `[B, T1 + T2, D]`.
4. Lewatkan ke blok-blok yang sama secara berurutan.
5. Kembalikan `self.final_norm(latents)`.

Contoh di bagian bawah file:
- `hidden_states_1`: `[1, 256, 1024]`
- `hidden_states_2`: `[1, 1024, 1024]` (total token 1280)
- Output: `[1, 64, 1024]` (tetap 64 token)

## Cara menjalankan

Pastikan perintah dijalankan dari folder `code/` ini (karena import menggunakan `from perceiver_block import PerceiverBlock`).

Jalankan dengan interpreter environment `osu`:

```powershell
& "C:\Users\fahri\anaconda3\envs\osu\python.exe" "independent_perceiver_resampler.py"
```

```powershell
& "C:\Users\fahri\anaconda3\envs\osu\python.exe" "shared_perceiver_resampler.py"
```

Output yang diharapkan (ukuran tensor):

```text
torch.Size([1, 64, 1024])
```

## Catatan penting

- **Kode demo langsung berjalan saat file di-import/dijalankan**: di bagian bawah kedua file resampler ada contoh pembuatan model, dummy tensor, dan `print(...)`. Biasanya ini dibungkus `if __name__ == "__main__":` agar aman saat di-import sebagai modul.
- **Inisialisasi latent kecil (`* 0.02`)**: membantu agar di awal training attention tidak "jenuh" dan latent tidak mengambil pola yang sama semua.
- **`num_latents` menentukan ukuran output**: berapa pun panjang sequence input, output akan selalu punya `num_latents` token.
- Kode ini adalah contoh edukasi/minimal, bukan implementasi Flamingo lengkap (belum termasuk vision encoder, koneksi ke LM, dsb.).

## Referensi paper

- Alayrac, J.-B., et al. (2022). *Flamingo: a Visual Language Model for Few-Shot Learning*. NeurIPS 2022. arXiv:2204.14198. https://arxiv.org/abs/2204.14198  
  (Paper utama yang memperkenalkan **Perceiver Resampler** untuk merangkum fitur visual menjadi token berjumlah tetap.)
- Jaegle, A., et al. (2021). *Perceiver: General Perception with Iterative Attention*. ICML 2021. arXiv:2103.03206. https://arxiv.org/abs/2103.03206  
  (Arsitektur Perceiver yang menjadi dasar ide latent + cross-attention.)
- Jaegle, A., et al. (2022). *Perceiver IO: A General Architecture for Structured Inputs & Outputs*. ICLR 2022. arXiv:2107.14795. https://arxiv.org/abs/2107.14795  
  (Pengembangan Perceiver untuk input/output terstruktur; relevan sebagai konteks tambahan.)

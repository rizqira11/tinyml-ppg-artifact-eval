# Pernyataan Ketersediaan Data dan Kode

Draf untuk naskah disertasi dan artikel turunannya. Bagian dalam `[kurung siku]` wajib diisi
dengan fakta yang sudah pasti. Jangan isi sebelum faktanya ada (misalnya nomor ethical clearance
atau DOI).

Sebelum dipakai, cocokkan isinya dengan dokumen etik yang disetujui komite. Formulir informed
consent yang ada (bagian G, "Kerahasiaan Data") menyatakan bahwa data hanya dapat diakses peneliti
utama dan pembimbing, dan tidak dibagikan ke pihak ketiga. Pernyataan di bawah mengikuti batasan
itu. Jika ingin data bisa diminta atau dibuka, persetujuannya harus diubah lewat amandemen etik
dan reconsent. Pernyataan ini tidak bisa mengubahnya sendiri.

## Versi Bahasa Indonesia (naskah disertasi)

**Ketersediaan data.** Data sinyal PPG dan metadata partisipan yang dikumpulkan dalam penelitian ini
tidak tersedia untuk publik dan tidak dapat dibagikan kepada pihak lain. Partisipan memberikan
persetujuan dengan ketentuan bahwa data hanya diakses oleh peneliti utama dan tim pembimbing, sesuai
persetujuan etik [nama komite etik, nomor ethical clearance, tanggal]. Data sintetis yang dipakai
untuk menguji pipeline dapat dibuat ulang sepenuhnya dengan skrip `simulate_dataset.py` di
repositori kode (seed generator 1234).

**Ketersediaan kode.** Kode untuk pelatihan model, kuantisasi INT8, evaluasi, firmware
TensorFlow Lite Micro dan pengukuran on-device tersedia di https://github.com/rizqira11/tinyml-ppg-artifact-eval dengan lisensi MIT.
Versi yang dipakai untuk hasil di naskah ini diarsipkan dengan DOI [DOI Zenodo] (rilis [vX.Y.Z]).

## English version (journal articles)

**Data availability.** The PPG recordings and participant metadata collected in this study are not
publicly available and cannot be shared, because participants consented to access by the principal
investigator and supervisors only, under ethics approval [committee name, approval number, date].
The synthetic data used to test the pipeline can be fully regenerated with `simulate_dataset.py` in
the code repository (generator seed 1234).

**Code availability.** Code for model training, INT8 quantisation, evaluation, the TensorFlow Lite
Micro firmware and on-device measurement is available at https://github.com/rizqira11/tinyml-ppg-artifact-eval under the MIT licence.
The version used for the reported results is archived at [Zenodo DOI] (release [vX.Y.Z]).

## Yang tidak boleh ditulis

- "Data tersedia atas permintaan yang wajar" (*available on reasonable request*). Kalimat ini
  bertentangan dengan informed consent saat ini. Pakai hanya jika etik sudah diamandemen.
- Klaim bahwa hasil di naskah berasal dari repositori ini, sebelum hasil tersebut benar-benar
  dihasilkan dari rekaman asli dengan `config.json` (`data_status: real`).

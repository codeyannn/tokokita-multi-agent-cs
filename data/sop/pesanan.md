# SOP Pesanan & Pembatalan (TokoKita)

## Poin 1.1: Syarat Pembatalan Pesanan
Pembatalan pesanan hanya dapat dilakukan apabila status pesanan masih `processing` (sedang diproses di gudang) atau `pending_payment`. Jika status pesanan masih `processing`, CS dapat langsung memproses pembatalan melalui sistem tanpa biaya pembatalan.

## Poin 1.2: Pesanan yang Tidak Dapat Dibatalkan
Pesanan dengan status `shipped` (sudah diserahkan ke kurir), `delivered` (sudah diterima), atau `cancelled` (sudah dibatalkan sebelumnya) **tidak dapat dibatalkan**. Untuk pesanan berstatus `delivered`, pelanggan dapat diarahkan ke prosedur refund apabila memenuhi syarat di SOP Refund.

## Poin 1.3: Validasi Nomor Pesanan
CS wajib memeriksa keberadaan nomor pesanan di sistem sebelum mengambil tindakan apa pun. Jika nomor pesanan tidak ditemukan di database, CS harus meminta pelanggan memeriksa kembali nomor pesanannya dan tidak boleh mengarang status pesanan.

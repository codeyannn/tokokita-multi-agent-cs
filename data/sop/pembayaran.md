# SOP Pembayaran & Kendala Transaksi (TokoKita)

## Poin 5.1: Metode Pembayaran yang Didukung
TokoKita mendukung pembayaran melalui Virtual Account (BCA, Mandiri, BRI), E-Wallet (GoPay, OVO, Dana), dan Kartu Kredit (Visa/Mastercard). Pembayaran COD tidak tersedia untuk transaksi di atas Rp2.000.000.

## Poin 5.2: Saldo Terpotong tetapi Status Belum Berubah
Jika saldo pelanggan sudah terpotong namun status pesanan masih `pending_payment` atau gagal, verifikasi otomatis dari bank/payment gateway membutuhkan waktu maksimal **1x24 jam**. Jika lebih dari 24 jam belum berubah, pelanggan diminta menyiapkan bukti transfer resmi untuk eskalasi ke tim Billing.

## Poin 5.3: Keamanan Data Pembayaran
CS **dilarang keras** meminta PIN, kode OTP, kata sandi, atau nomor CVV kartu kredit pelanggan dalam kondisi apa pun.

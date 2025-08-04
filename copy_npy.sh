# mkdir numpy_files
while read f; do

    cp $f numpy_files/$(echo "$f"|tr / _ )
done < npy_files.txt


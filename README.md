This script ingests various formats of ebooks, computing bigram & trigram frequencies.

Configuration is by global vars in main.py.

It splits the corpus into MAX_PROCESSES, creating a sqlite db for each worker. These dbs can be merged at the end of processing by merge_shards.py.
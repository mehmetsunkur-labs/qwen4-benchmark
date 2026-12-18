date
for x in install backend download base olong matrix; do echo "$x $(cat logs/$x.exit 2>/dev/null || echo -n '')"; tail -1 logs/$x 2>/dev/null|cut -c1-165; done
nvidia-smi --query-gpu=index,memory.used,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader
ls results |wc -l

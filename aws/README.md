# Training on AWS

The arm is driven from the Mac. AWS only trains models: copy the data up, train, copy the model back.

## One-time setup

1. **GPU quota.** Service Quotas -> EC2 -> "Running On-Demand G and VT instances", in **us-west-2**.
   12 vCPUs = three g5.xlarge at once. (Requested 2026-11-27.)
2. **Billing alarm.** Billing -> Budgets -> create a monthly cost budget of e.g. $300 with an email alert.
   A forgotten instance is the main way credits disappear.
3. **SSH key.** EC2 -> Key pairs -> create `so101` (.pem), save it to `~/.ssh/so101.pem`, then
   `chmod 400 ~/.ssh/so101.pem`.

## Each training session

1. **Launch** (EC2 -> Launch instance), one per data size:
   - AMI: *Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*. It has the GPU driver.
   - Type: `g5.xlarge` (1x A10G 24 GB, about $1/hour).
   - Key pair: `so101`. Network: allow SSH from *My IP* only.
   - Storage: 100 GB gp3.
2. **Push** code and data, and install: `aws/push.sh ubuntu@<public-ip>`
3. **Train** (in tmux, so closing the laptop doesn't kill it):
   ```
   ssh ubuntu@<ip> -t 'tmux new -A -s train'
   ~/so101/projects/block_to_bin/train.sh 50
   ```
   Detach with `Ctrl-b d`. ACT at 30k steps takes about 1-2 hours on an A10G.
4. **Pull** the model: `aws/pull.sh ubuntu@<ip> 50`
5. **Stop or terminate the instance.** Terminate if you're done with it; a stopped instance
   still bills for its disk.

## Cost per scaling run

3 models x ~2 hours x ~$1/hour = about $6. The $5000 credit is not the constraint.

obj-m += nvbridge.o
KDIR ?= /lib/modules/6.12.117+deb13-arm64/build

all:
	$(MAKE) -C $(KDIR) M=$(PWD) modules

clean:
	$(MAKE) -C $(KDIR) M=$(PWD) clean

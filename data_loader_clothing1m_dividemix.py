import os
import torch
import copy
import random
import json
from utils.randaug import *
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import numpy as np
from PIL import Image


def unpickle(file):
    import _pickle as cPickle
    with open(file, 'rb') as fo:
        dict = cPickle.load(fo, encoding='latin1')
    return dict


class clothing1m_dataset(Dataset):
    def __init__(self, root, transform, mode, transform_s=None, num_samples=0, pred=[], probability=[], probability2=[],
                 paths=[], print_show=False):
        # def __init__(self, root, transform, mode, num_samples=0, pred=[], probability=[], paths=[], num_class=14):
        # todo code about paths
        self.transform = transform
        self.transform_s = transform_s
        self.mode = mode
        self.print_show = print_show

        self.root = root

        self.train_labels = {}
        self.test_labels = {}
        self.val_labels = {}

        with open('%s/noisy_label_kv.txt' % self.root, 'r') as f:
            lines = f.read().splitlines()
            for l in lines:
                entry = l.split()
                img_path = entry[0][7:]
                self.train_labels[img_path] = int(entry[1])
        with open('%s/clean_label_kv.txt' % self.root, 'r') as f:
            lines = f.read().splitlines()
            for l in lines:
                entry = l.split()
                img_path = entry[0][7:]
                self.test_labels[img_path] = int(entry[1])

        self.nb_classes = 14

        if self.mode == 'test':
            self.test_imgs = []
            with open('%s/clean_test_key_list.txt' % self.root, 'r') as f:
                lines = f.read().splitlines()
                for l in lines:
                    img_path = l[7:]
                    self.test_imgs.append(img_path)
        elif self.mode == 'val':
            self.val_imgs = []
            with open('%s/clean_val_key_list.txt' % self.root, 'r') as f:
                lines = f.read().splitlines()
                for l in lines:
                    img_path = l[7:]
                    self.val_imgs.append(img_path)

        # elif mode == 'all':
        #     train_imgs = []
        #     with open('%s/noisy_train_key_list.txt' % self.root, 'r') as f:
        #         lines = f.read().splitlines()
        #         for l in lines:
        #             img_path = '%s/' % self.root + l[7:]
        #             train_imgs.append(img_path)
        #     random.shuffle(train_imgs)
        #     class_num = torch.zeros(self.nb_classes)
        #     self.train_imgs = []
        #     for impath in train_imgs:
        #         label = self.train_labels[impath]
        #         if class_num[label] < (num_samples / 14) and len(self.train_imgs) < num_samples:
        #             self.train_imgs.append(impath)
        #             class_num[label] += 1
        #     random.shuffle(self.train_imgs)
        # elif self.mode == "labeled":
        #     train_imgs = paths
        #     pred_idx = pred.nonzero()[0]
        #     self.train_imgs = [train_imgs[i] for i in pred_idx]
        #     self.probability = [probability[i] for i in pred_idx]
        #     print("%s data has a size of %d" % (self.mode, len(self.train_imgs)))
        # elif self.mode == "unlabeled":
        #     train_imgs = paths
        #     pred_idx = (1 - pred).nonzero()[0]
        #     self.train_imgs = [train_imgs[i] for i in pred_idx]
        #     self.probability = [probability[i] for i in pred_idx]
        #     print("%s data has a size of %d" % (self.mode, len(self.train_imgs)))

        else:
            train_imgs = []
            with open('%s/noisy_train_key_list.txt' % self.root, 'r') as f:
                lines = f.read().splitlines()
                for i,l in enumerate(lines):
                    img_path = l[7:]
                    train_imgs.append(img_path)
            random.shuffle(train_imgs)
            class_num = torch.zeros(self.nb_classes)
            self.train_imgs = []
            noise_label = []
            for impath in train_imgs:
                label = self.train_labels[impath]
                if class_num[label] < (num_samples / 14) and len(self.train_imgs) < num_samples:
                    self.train_imgs.append(impath)
                    class_num[label] += 1
                    noise_label.append(label)
            random.shuffle(self.train_imgs)

            if self.mode == 'all_lab':
                self.probability = probability
                self.probability2 = probability2
                self.noise_label = noise_label
            elif self.mode == 'all':
                self.noise_label = noise_label
            else:
                if self.mode == "labeled":
                    pred_idx = pred.nonzero()[0]
                    self.probability = [probability[i] for i in pred_idx]
                elif self.mode == "unlabeled":
                    pred_idx = (1 - pred).nonzero()[0]
                self.train_imgs = self.train_imgs[pred_idx]
                self.noise_label = noise_label

    def __getitem__(self, index):
        if self.mode == 'labeled':
            img_path = self.train_imgs[index]
            target = self.train_labels[img_path]
            prob = self.probability[index]
            img = Image.open(os.path.join(self.root, 'images', img_path))
            img = img.convert('RGB')
            img1 = self.transform(img)
            img2 = self.transform_s(img)
            return img1, img2, target, prob
        elif self.mode == 'unlabeled':
            img_path = self.train_imgs[index]
            img = Image.open(os.path.join(self.root, 'images', img_path))
            img = img.convert('RGB')
            img1 = self.transform(img)
            img2 = self.transform_s(img)
            return img1, img2
        elif self.mode == 'all_lab':
            img_path = self.train_imgs[index]
            target = self.train_labels[img_path]
            prob, prob2 = self.probability[index], self.probability2[index]
            true_labels = self.train_labels[img_path]
            img = Image.open(os.path.join(self.root, 'images', img_path))
            img = img.convert('RGB')
            img1 = self.transform(img)
            img2 = self.transform_s(img)
            return img1, img2, target, prob, prob2, true_labels, index
        elif self.mode == 'all':
            img_path = self.train_imgs[index]
            target = self.train_labels[img_path]
            img = Image.open(os.path.join(self.root, 'images', img_path))
            img = img.convert('RGB')
            if self.transform_s is not None:
                img1 = self.transform(img)
                img2 = self.transform_s(img)
                return img1, img2, target, index
            else:
                img = self.transform(img)
                return img, target, index
        elif self.mode == 'all2':
            img_path = self.train_imgs[index]
            target = self.train_labels[img_path]
            img = Image.open(os.path.join(self.root, 'images', img_path))
            img = img.convert('RGB')
            img1 = self.transform(img)
            img2 = self.transform_s(img)
            return img1, img2, target, index
        elif self.mode == 'test':
            img_path = self.test_imgs[index]
            target = self.test_labels[img_path]
            img = Image.open(os.path.join(self.root, 'images', img_path))
            img = img.convert('RGB')
            img = self.transform(img)
            return img, target

    def __len__(self):
        if self.mode == 'test':
            return len(self.test_imgs)
        if self.mode == 'val':
            return len(self.val_imgs)
        else:
            return len(self.train_imgs)


class clothing1m_dataloader():
    def __init__(self, root, batch_size, num_batches, num_workers):
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.num_batches = num_batches
        self.root = root

        self.transform_train = transforms.Compose([
            transforms.Resize(256),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.6959, 0.6537, 0.6371), (0.3113, 0.3192, 0.3214)),
        ])
        self.transform_train_s = copy.deepcopy(self.transform_train)
        self.transform_train_s.transforms.insert(0, RandomAugment(3, 5))
        self.transform_test = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize((0.6959, 0.6537, 0.6371), (0.3113, 0.3192, 0.3214)),
        ])

        self.print_show = True

    def run(self, mode, pred=[], prob=[], prob2=[], paths=[]):
        if mode == "warmup":
            warmup_dataset = clothing1m_dataset(
                root=self.root,
                transform=self.transform_train,
                transform_s=self.transform_train_s,
                mode="all",
                print_show=self.print_show,
                num_samples=self.num_batches * self.batch_size, # self.num_batches * self.batch_size * 2
            )
            warmup_loader = DataLoader(
                dataset=warmup_dataset,
                batch_size=self.batch_size, # self.batch_size * 2
                shuffle=True,
                num_workers=self.num_workers)
            self.print_show = False
            # never show noisy rate again
            return warmup_loader, list(warmup_dataset.noise_label)

        elif mode == "train":
            labeled_dataset = clothing1m_dataset(
                root=self.root,
                transform=self.transform_train,
                mode="all_lab",
                pred=pred,
                probability=prob,
                probability2=prob2,
                transform_s=self.transform_train_s,
                # paths=paths
            )
            labeled_trainloader = DataLoader(
                dataset=labeled_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.num_workers,
                pin_memory=True,
                drop_last=True,
            )
            return labeled_trainloader, list(labeled_dataset.train_labels.values())

        elif mode == "test":
            test_dataset = clothing1m_dataset(
                root=self.root,
                transform=self.transform_test,
                mode="test",
            )
            test_loader = DataLoader(
                dataset=test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            )
            return test_loader

        elif mode == "eval_train":
            eval_dataset = clothing1m_dataset(
                root=self.root,
                transform=self.transform_test,
                mode="all",
                num_samples=self.num_batches * self.batch_size
            )
            eval_loader = DataLoader(
                dataset=eval_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            )
            return eval_loader
